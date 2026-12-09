import argparse
import gc
import json
import os
import time
import numpy as np
import soundfile as sf

#### 1. GLOBAL PARAMETERS
# 1. CONFIGURATION FOR 120 BPM GRID-ALIGNED MELODY EXTRACTION (48KHZ MONO, KEY C)
BPM = 120.0
SECONDS_PER_BEAT = 60.0 / BPM
BEAT_MS = SECONDS_PER_BEAT * 1000.0
BEATS_PER_MEASURE = 4
SECONDS_PER_MEASURE = BEATS_PER_MEASURE * SECONDS_PER_BEAT
# 2.0s at 120 BPM
# 8m solo + 6m analysis (with 2m / 4.0s compute buffer) + 8m playback loop
SOLO_MEASURES = 8
ANALYSIS_MEASURES = 6
BUFFER_MEASURES = 2
PLAYBACK_MEASURES = 8
ACTIVE_ANALYSIS_MEASURES = ANALYSIS_MEASURES
# 6m analysis window (12.0s)
FULL_TRADE_CYCLE_MEASURES = SOLO_MEASURES + PLAYBACK_MEASURES
# 16m full human/AI trade cycle

HOP_SECONDS = 0.01
FRAME_SECONDS = 0.04
MIN_FREQ_HZ = 65.0
MAX_FREQ_HZ = 1200.0
DB_FLOOR = -60.0
DB_CEIL = 0.0
SILENCE_DB_THRESHOLD = -50.0
PEAK_CORR_THRESHOLD = 0.35
TARGET_KEY = "C"

# Supported beat subdivision presets at 120 BPM:
GRID_SUBDIVISIONS_16TH = 4
GRID_SUBDIVISIONS_32ND = 8
SUPPORTED_SUBDIVISIONS = (GRID_SUBDIVISIONS_16TH, GRID_SUBDIVISIONS_32ND)
DEFAULT_QUANTIZE_SUBDIVISIONS = GRID_SUBDIVISIONS_32ND

#### 2. PITCH, AMPLITUDE & 16M TRADING WINDOW HELPERS
def freq_to_midi(freq_hz):
    """Convert frequency in Hz to continuous MIDI note number (A4 = 440 Hz -> MIDI 69)."""
    if freq_hz is None or freq_hz <= 0:
        return None
    return float(69.0 + 12.0 * np.log2(freq_hz / 440.0))


def db_to_128(db_val, db_floor=DB_FLOOR, db_ceil=DB_CEIL):
    """Map decibel value linearly into integer range [0, 127]."""
    norm = (db_val - db_floor) / (db_ceil - db_floor)
    clamped = np.clip(norm, 0.0, 1.0)
    return int(round(float(clamped) * 127.0))


def _peak_db_in_band(db_spectrum, freqs_fft, f_low, f_high):
    """Return max dB within [f_low, f_high], or spectrum min if no bin falls in range."""
    mask = (freqs_fft >= f_low) & (freqs_fft <= f_high)
    if np.any(mask):
        return float(np.max(db_spectrum[mask]))
    return float(np.min(db_spectrum))


def quantize_beat_120bpm(beat_pos, subdivisions=DEFAULT_QUANTIZE_SUBDIVISIONS):
    """Snap a continuous beat position at 120 BPM to the nearest grid subdivision (e.g., 4=16th, 8=32nd)."""
    subdiv = max(1, int(subdivisions))
    grid_step_beats = 1.0 / subdiv
    q_beat = round(beat_pos / grid_step_beats) * grid_step_beats
    q_sec = q_beat * SECONDS_PER_BEAT
    return float(q_sec), float(q_beat)


def classify_trading_window(beat_pos):
    """
    Maps a beat position at 120 BPM into the 16-measure alternating cycle:
- Bars 1..8  (0..7 in cycle): Human 8m solo; bars 1..6 (0..5) are the 6m analysis
        window and bars 7..8 (6..7) are the 2m (4.0s) compute buffer before playback.
- Bars 9..16 (8..15 in cycle): Model plays back 8m solo.
    """
    safe_beat = max(0.0, float(beat_pos))
    measure_idx = int(safe_beat // BEATS_PER_MEASURE)
    beat_in_bar = float(safe_beat % BEATS_PER_MEASURE)

    cycle_idx = measure_idx // FULL_TRADE_CYCLE_MEASURES
    bar_in_cycle = measure_idx % FULL_TRADE_CYCLE_MEASURES  # 0..15

    in_human_solo_8m = bar_in_cycle < SOLO_MEASURES
    in_analysis_6m = bar_in_cycle < ANALYSIS_MEASURES
    buffer_start_bar_in_cycle = max(0, SOLO_MEASURES - BUFFER_MEASURES)  # index 6 -> bar 7
    in_2m_compute_buffer = in_human_solo_8m and (bar_in_cycle >= buffer_start_bar_in_cycle)

    if in_human_solo_8m:
        if in_2m_compute_buffer:
            trade_phase = "HUMAN_SOLO_8M_COMPUTE_2M"
        elif in_analysis_6m:
            trade_phase = "HUMAN_SOLO_8M_ANALYZE_6M"
        else:
            trade_phase = "HUMAN_SOLO_8M_POST_ANALYSIS"
        phase_bar = bar_in_cycle + 1
        bar_in_analysis_6m = (bar_in_cycle + 1) if in_analysis_6m else None
    else:
        trade_phase = "MODEL_PLAYBACK_8M"
        phase_bar = (bar_in_cycle - SOLO_MEASURES) + 1
        bar_in_analysis_6m = None

    return {
        "measure_idx": measure_idx,
        "beat_in_bar": round(beat_in_bar, 6),
        "trade_cycle_16m": cycle_idx,
        "bar_in_cycle_16m": bar_in_cycle + 1,
        "bar_in_solo_8m": (bar_in_cycle + 1) if in_human_solo_8m else None,
        "bar_in_playback_8m": phase_bar if not in_human_solo_8m else None,
        "in_analysis_6m": bool(in_analysis_6m),
        "bar_in_analysis_6m": bar_in_analysis_6m,
        "in_2m_compute_buffer": bool(in_2m_compute_buffer),
        "phase_bar": phase_bar,
        "trade_phase": trade_phase,
    }


def iter_frame_features(
    samples,
    sr,
    quantize=True,
    quantize_subdivisions=DEFAULT_QUANTIZE_SUBDIVISIONS,
):
    """
    Yields frame dicts one at a time to keep RAM low on long @ 48kHz mono stems:
1. Estimate f0 via autocorrelation (Wiener-Khinchin + parabolic peak refinement).
2. Convert frequency to continuous/integer MIDI note.
3. Compute RFFT dB spectrum and take peak dB near pitch (or in [MIN_FREQ_HZ, MAX_FREQ_HZ]).
4. Optionally quantize time/beat onto a 120 BPM grid (16th=4, 32nd=8, or unquantized).
5. Tag position inside the 16-measure (8m human solo / 6m analysis / 2m [4.0s] compute / 8m model playback) cycle.
    """
    if sr is None or sr <= 0 or samples is None:
        return
    samples_arr = np.asarray(samples)
    if samples_arr.ndim != 1 or len(samples_arr) == 0:
        # Because we want mono explicitly
        return

    hop_len = max(1, int(round(HOP_SECONDS * sr)))
    win_len = max(hop_len, int(round(FRAME_SECONDS * sr)))
    # We want the big brother for autocorrelation rfft

    if len(samples_arr) < win_len:
        return

    # Initiating the rfft dimension
    n_fft = 1
    while n_fft < win_len:
        n_fft *= 2
    acf_fft_len = 2 * n_fft
    # Multiple of 2 for better compute

    window = np.hanning(win_len).astype(np.float64)
    win_sum = float(np.sum(window))
    mag_scale = (win_sum / 2.0) if win_sum > 0 else 1.0
    inv_mag_scale = 1.0 / mag_scale

    freqs_fft = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    # Just a constant
    valid_band = (freqs_fft >= MIN_FREQ_HZ) & (freqs_fft <= MAX_FREQ_HZ)

    min_lag = max(1, int(sr / MAX_FREQ_HZ))
    max_lag = min(win_len - 1, int(sr / MIN_FREQ_HZ))
    has_valid_lags = max_lag >= min_lag
    fallback_acf = np.zeros(max(1, max_lag - min_lag + 1), dtype=np.float64)
    # Booleans because otherwise it gets too much stretched along the editor horizon

    # Variables make life easy
    inv_sec_per_beat = 1.0 / SECONDS_PER_BEAT
    inv_sr = 1.0 / sr
    q_bool = bool(quantize)
    # Quantize or no with a touch
    q_subdiv = max(1, int(quantize_subdivisions)) if q_bool else None
    grid_step_beats = (1.0 / q_subdiv) if q_bool else 0.0
    inv_grid_step_beats = float(q_subdiv) if q_bool else 0.0

    # For loop and instance assignments
    last_start = len(samples_arr) - win_len
    rfft = np.fft.rfft
    irfft = np.fft.irfft
    abs_fn = np.abs
    log10_fn = np.log10
    max_fn = np.maximum
    argmax_fn = np.argmax

    for start in range(0, last_start + 1, hop_len):
        frame = samples_arr[start : start + win_len] * window
        raw_time_sec = start * inv_sr
        raw_beat_pos = raw_time_sec * inv_sec_per_beat

        if q_bool:
            out_beat_pos = round(raw_beat_pos * inv_grid_step_beats) * grid_step_beats
            out_time_sec = out_beat_pos * SECONDS_PER_BEAT
        else:
            out_time_sec, out_beat_pos = raw_time_sec, raw_beat_pos

        # Real FFT magnitude -> dB spectrum
        spec = rfft(frame, n=n_fft)
        # We should get n_fft/2+1 members because of Nyquist.
        mag = abs_fn(spec) * inv_mag_scale
        db_spectrum = 20.0 * log10_fn(max_fn(mag, 1e-12))

        # Autocorrelation via Wiener-Khinchin theorem
        acf_spec = rfft(frame, n=acf_fft_len)
        acf_power = (acf_spec.real * acf_spec.real) + (acf_spec.imag * acf_spec.imag)
        acf_fft = irfft(acf_power, n=acf_fft_len)[:win_len]

        if acf_fft[0] <= 1e-12 or not has_valid_lags:
            acf = fallback_acf
            best_idx = 0
            peak_corr = 0.0
            # Zeros
        else:
            acf = acf_fft[min_lag : max_lag + 1] / acf_fft[0]
            best_idx = int(argmax_fn(acf))
            peak_corr = float(acf[best_idx])
            # Chosen

        best_lag = float(min_lag + best_idx)
        if 0 < best_idx < len(acf) - 1:
            denom = acf[best_idx - 1] - 2.0 * acf[best_idx] + acf[best_idx + 1]
            if abs(denom) > 1e-12:
                delta = 0.5 * (acf[best_idx - 1] - acf[best_idx + 1]) / denom
                if delta < -0.5:
                    delta = -0.5
                elif delta > 0.5:
                    delta = 0.5
                best_lag += float(delta)
                # Maxima, second order derrivative, denom and delta

        est_freq = (sr / best_lag) if best_lag > 0 else 0.0
        # Transcribed frequency

        if est_freq > 0.0 and peak_corr > PEAK_CORR_THRESHOLD:
            pitch_db = _peak_db_in_band(
                db_spectrum, freqs_fft, est_freq * 0.95, est_freq * 1.05
            )
        elif np.any(valid_band):
            pitch_db = float(np.max(db_spectrum[valid_band]))
            # White noise
        else:
            pitch_db = float(np.min(db_spectrum))

        in_pitch_range = MIN_FREQ_HZ <= est_freq <= MAX_FREQ_HZ
        is_voiced = (
            in_pitch_range
            and (peak_corr > PEAK_CORR_THRESHOLD)
            and (pitch_db >= SILENCE_DB_THRESHOLD)
        )

        # Midi Data and Trading Flags
        midi_float = freq_to_midi(est_freq) if is_voiced else None
        midi_int = int(round(midi_float)) if midi_float is not None else None
        amp_128 = db_to_128(pitch_db)
        win_info = classify_trading_window(out_beat_pos)

        # Current Dictionary
        frame_out = {
            "time_sec": round(out_time_sec, 6),
            "beat_120bpm": round(out_beat_pos, 6),
            "raw_time_sec": round(raw_time_sec, 6),
            "raw_beat_120bpm": round(raw_beat_pos, 6),
            "quantized": q_bool,
            "quantize_subdivisions": q_subdiv,
            "freq_hz": round(est_freq, 2) if is_voiced else 0.0,
            "midi_float": round(midi_float, 3) if midi_float is not None else None,
            "midi_note": midi_int,
            "pitch_db": round(pitch_db, 2),
            "amp_128": amp_128,
        }
        frame_out.update(win_info)
        yield frame_out


def extract_frame_pitch_and_amp_128(
    samples,
    sr,
    quantize=True,
    quantize_subdivisions=DEFAULT_QUANTIZE_SUBDIVISIONS,
):
    """Materializes frame feature dicts into a list."""
    return list(
        iter_frame_features(
            samples,
            sr,
            quantize=quantize,
            quantize_subdivisions=quantize_subdivisions,
        )
    )


#### 3. STREAMING WAV -> JSON EXTRACTION (TRAIN.WAV & VAL.WAV)
def extract_wav_to_json(
    wav_path: str,
    out_json_path: str,
    quantize: bool = True,
    quantize_subdivisions: int = DEFAULT_QUANTIZE_SUBDIVISIONS,
    pretty_json: bool = False,
):
    """Streams frame features directly to disk to keep peak RAM low on 16GB systems."""
    t_start = time.perf_counter()
    info = sf.info(wav_path)
    sr = int(info.samplerate)
    audio, _ = sf.read(wav_path, dtype="float64", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    out_dir = os.path.dirname(out_json_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    header = {
        "source_file": os.path.basename(wav_path),
        "sample_rate": sr,
        "key": TARGET_KEY,
        "bpm": BPM,
        "seconds_per_measure": SECONDS_PER_MEASURE,
        "solo_measures": SOLO_MEASURES,
        "analysis_measures": ANALYSIS_MEASURES,
        "active_analysis_measures": ACTIVE_ANALYSIS_MEASURES,
        "buffer_measures": BUFFER_MEASURES,
        "buffer_seconds": BUFFER_MEASURES * SECONDS_PER_MEASURE,
        "playback_measures": PLAYBACK_MEASURES,
        "full_trade_cycle_measures": FULL_TRADE_CYCLE_MEASURES,
        "hop_seconds": HOP_SECONDS,
        "quantized": bool(quantize),
        "unquantized_timing": not bool(quantize),
        "quantize_subdivisions": int(quantize_subdivisions) if quantize else None,
    }

    frame_count = 0
    with open(out_json_path, "w", encoding="utf-8") as f:
        header_str = json.dumps(header, indent=2 if pretty_json else None)
        # Replace final '}' with ',"frames":[' so streamed items form a valid JSON array
        prefix = header_str.rstrip()[:-1] + (',\n  "frames": [\n' if pretty_json else ',"frames":[')
        f.write(prefix)

        for idx, frame_dict in enumerate(
            iter_frame_features(
                audio,
                sr,
                quantize=quantize,
                quantize_subdivisions=quantize_subdivisions,
            )
        ):
            if idx > 0:
                f.write(",\n" if pretty_json else ",")
            f.write(
                json.dumps(
                    frame_dict,
                    separators=(", ", ": ") if pretty_json else (",", ":"),
                )
            )
            frame_count += 1

        f.write("\n  ]\n}\n" if pretty_json else "]}\n")

    del audio
    gc.collect()

    dt = time.perf_counter() - t_start
    mode_label = (
        f"quantized (subdivisions={quantize_subdivisions}, 1/{quantize_subdivisions} beat)"
        if quantize
        else "unquantized"
    )
    print(f"Saved {frame_count} {mode_label} frames in {dt:.2f}s -> {out_json_path}")
    return out_json_path


def process_train_val(
    train_wav="train.wav",
    val_wav="val.wav",
    train_json="train.json",
    val_json="val.json",
    quantize=True,
    quantize_subdivisions=DEFAULT_QUANTIZE_SUBDIVISIONS,
    pretty_json=False,
):
    """Processes train.wav and val.wav sequentially."""
    for wav_p, json_p in [(train_wav, train_json), (val_wav, val_json)]:
        if os.path.exists(wav_p):
            extract_wav_to_json(
                wav_p,
                json_p,
                quantize=quantize,
                quantize_subdivisions=quantize_subdivisions,
                pretty_json=pretty_json,
            )
        else:
            print(f"Skipping missing file: '{wav_p}'")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="120 BPM Pitch & Amplitude Feature Extractor for 16m Cycle (8m Solo / 6m Analysis / 2m Buffer / 8m Playback)"
    )
    parser.add_argument("-train_wav", type=str, default="train.wav", help="Training 48kHz mono WAV")
    parser.add_argument("-val_wav", type=str, default="val.wav", help="Validation 48kHz mono WAV")
    parser.add_argument(
        "-grid",
        type=int,
        choices=[16, 32],
        default=32,
        help="16 (16th notes, subdiv=4) or 32 (32nd notes, subdiv=8)",
    )
    parser.add_argument("-unquantized", action="store_true", help="Export unquantized timing")
    parser.add_argument(
        "-all_modes",
        action="store_true",
        help="Export q32 (train.json/val.json), unquantized (unquantized_train.json/unquantized_val.json), and q16",
    )
    parser.add_argument("-pretty", action="store_true", help="Write indented JSON (larger & slower on long files)")
    known_args, _ = parser.parse_known_args(argv)
    return known_args


if __name__ == "__main__":
    args = parse_args()
    subdiv = GRID_SUBDIVISIONS_32ND if args.grid == 32 else GRID_SUBDIVISIONS_16TH
    quant_flag = not args.unquantized

    if args.all_modes:
        process_train_val(
            train_wav=args.train_wav,
            val_wav=args.val_wav,
            train_json="train.json",
            val_json="val.json",
            quantize=True,
            quantize_subdivisions=GRID_SUBDIVISIONS_32ND,
            pretty_json=args.pretty,
        )
        process_train_val(
            train_wav=args.train_wav,
            val_wav=args.val_wav,
            train_json="unquantized_train.json",
            val_json="unquantized_val.json",
            quantize=False,
            quantize_subdivisions=None,
            pretty_json=args.pretty,
        )
        process_train_val(
            train_wav=args.train_wav,
            val_wav=args.val_wav,
            train_json="train_q16_120.json",
            val_json="val_q16_120.json",
            quantize=True,
            quantize_subdivisions=GRID_SUBDIVISIONS_16TH,
            pretty_json=args.pretty,
        )
    else:
        if quant_flag:
            t_out = "train.json" if args.grid == 32 else "train_q16_120.json"
            v_out = "val.json" if args.grid == 32 else "val_q16_120.json"
        else:
            t_out = "unquantized_train.json"
            v_out = "unquantized_val.json"

        process_train_val(
            train_wav=args.train_wav,
            val_wav=args.val_wav,
            train_json=t_out,
            val_json=v_out,
            quantize=quant_flag,
            quantize_subdivisions=subdiv if quant_flag else None,
            pretty_json=args.pretty,
        )