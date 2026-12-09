import copy
import os
import random
from music21 import chord, clef, duration, environment, key, metadata, meter, note, pitch, stream

us = environment.UserSettings()
p = "/home/shaique2384/App Image/MuseScore-Studio-4.7.7.261109195-x86_64.AppImage"
us["musicxmlPath"] = p
us["musescoreDirectPNGPath"] = p
print("musicxmlPath:", us["musicxmlPath"])
print("musescoreDirectPNGPath:", us["musescoreDirectPNGPath"])

SIXTEENTH_QL = 0.25
MAX_CHROMATIC_CHUNK = 4
CHORD_QL = 2.0
BEATS_PER_MEASURE = 4.0

MELODY_LOW_MIDI = pitch.Pitch("C4").midi   # 60
MELODY_HIGH_MIDI = pitch.Pitch("C7").midi  # 96
CHORD_LOW_MIDI = pitch.Pitch("C2").midi    # 36
CHORD_HIGH_MIDI = pitch.Pitch("C4").midi   # 60


def clamp_or_reflect_index(idx: int, max_len: int) -> int:
    """Reflect out-of-range indices back inside [0, max_len - 1] like a billiard bounce."""
    if max_len <= 1:
        return 0
    while idx < 0 or idx >= max_len:
        if idx < 0:
            idx = -idx
        if idx >= max_len:
            idx = (2 * max_len - 1) - idx
    return idx


def clamp_pitch_to_midi_range(p: pitch.Pitch, low_midi: int, high_midi: int) -> pitch.Pitch:
    """Fold a Pitch object into [low_midi, high_midi] via octave shifts."""
    out = copy.deepcopy(p)
    while out.midi < low_midi:
        out.midi += 12
    while out.midi > high_midi:
        out.midi -= 12
    if out.midi < low_midi:
        out.midi = low_midi
    elif out.midi > high_midi:
        out.midi = high_midi
    return out


def build_closed_chord_c2_c4(
    scale_pool: list[pitch.Pitch],
    root_idx: int,
    low_midi: int = CHORD_LOW_MIDI,
    high_midi: int = CHORD_HIGH_MIDI,
    max_closed_span: int = 7,
    num_voices: int = 4,
) -> list[pitch.Pitch]:
    """Build a closed chord cell from diatonic scale pitches strictly within [C2..C4]."""
    if not scale_pool:
        return []

    # Pick diatonic chord-tone candidates (root, 3rd, 5th, 7th in scale steps)
    voicing_offsets = [0, 2, 4, 6]
    candidates = [
        clamp_pitch_to_midi_range(
            scale_pool[clamp_or_reflect_index(root_idx + offset, len(scale_pool))],
            low_midi,
            high_midi,
        )
        for offset in voicing_offsets
    ]
    candidates.sort(key=lambda p: p.midi)

    closed: list[pitch.Pitch] = []
    seen_midis = set()

    for cand in candidates:
        if len(closed) >= num_voices:
            break
        placed = copy.deepcopy(cand)
        if closed:
            # Try octave shifts (±12) so the pitch lands within max_closed_span of the previous voice
            best_pitch = None
            best_dist = float("inf")
            for shift in (-12, 0, 12):
                test_midi = placed.midi + shift
                if low_midi <= test_midi <= high_midi and test_midi not in seen_midis:
                    dist = abs(test_midi - closed[-1].midi)
                    if dist <= max_closed_span and dist < best_dist:
                        best_dist = dist
                        p_try = copy.deepcopy(placed)
                        p_try.midi = test_midi
                        best_pitch = p_try
            if best_pitch is not None:
                placed = best_pitch
            elif placed.midi in seen_midis:
                # Fallback: find any unused octave of this pitch class within [low_midi..high_midi]
                fallback_found = False
                for shift in (-24, -12, 12, 24):
                    test_midi = cand.midi + shift
                    if low_midi <= test_midi <= high_midi and test_midi not in seen_midis:
                        placed.midi = test_midi
                        fallback_found = True
                        break
                if not fallback_found:
                    continue

        closed.append(placed)
        seen_midis.add(placed.midi)

    closed.sort(key=lambda p: p.midi)
    return closed


def rewrite_sequence(sequence, rules: dict, context_sensitive: bool = False):
    """Rewrite a list or string using context-free or (left, symbol, right) context-sensitive rules."""
    is_string = isinstance(sequence, str)
    items = list(sequence)
    translated = [[sym] for sym in items]

    for i, sym in enumerate(items):
        if not context_sensitive:
            if sym in rules:
                translated[i] = list(rules[sym])
        else:
            for ctx_key, replacement in rules.items():
                left_len = len(ctx_key[0])
                right_len = len(ctx_key[-1])
                left_ctx = tuple(items[max(0, i - left_len):i])
                right_ctx = tuple(items[i + 1:i + 1 + right_len])
                if (left_ctx, sym, right_ctx) == ctx_key:
                    translated[i] = list(replacement)

    flattened = [tok for chunk in translated for tok in chunk]
    return "".join(flattened) if is_string else flattened


def run_l_system(axiom, rules_or_table, iterations: int, context_sensitive: bool = False):
    """Run an L-system for `iterations` generations using a single rule dict or stochastic rule list."""
    current = axiom
    for _ in range(iterations):
        active_rules = random.choice(rules_or_table) if isinstance(rules_or_table, list) else rules_or_table
        current = rewrite_sequence(current, active_rules, context_sensitive=context_sensitive)
    return current


def symbols_to_melody_part(
    symbol_seq: str,
    start_pitch: str = "C5",
    num_measures: int = 8,
    chromatic_prob: float = 0.15,
    max_chunk_notes: int = MAX_CHROMATIC_CHUNK,
):
    """Map L-system symbols into a Key-of-C melody Part (C4..C7) aligned to `num_measures`."""
    interval_map = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
    duration_map = {"X": 0.25, "Y": 0.5, "Z": 0.75}

    interval_direction = 1
    curr_pitch = clamp_pitch_to_midi_range(pitch.Pitch(start_pitch), MELODY_LOW_MIDI, MELODY_HIGH_MIDI)
    curr_ql = SIXTEENTH_QL
    chunk_limit = max(1, min(4, int(max_chunk_notes)))
    target_ql = num_measures * BEATS_PER_MEASURE
    elapsed_ql = 0.0

    melody_part = stream.Part(id="Melody_C")
    melody_part.append(clef.TrebleClef())
    melody_part.append(meter.TimeSignature("4/4"))
    melody_part.append(key.Key("C"))

    def append_capped_note(p_obj: pitch.Pitch, ql_val: float):
        nonlocal elapsed_ql
        remaining = target_ql - elapsed_ql
        if remaining <= 1e-6:
            return
        actual_ql = min(ql_val, remaining)
        melody_part.append(note.Note(copy.deepcopy(p_obj), duration=duration.Duration(actual_ql)))
        elapsed_ql += actual_ql

    for symbol in symbol_seq:
        if elapsed_ql >= target_ql - 1e-6:
            break
        if symbol in duration_map:
            curr_ql = duration_map[symbol] / 2.0
        elif symbol == "G":
            interval_direction *= -1
        elif symbol in interval_map:
            next_pitch = curr_pitch.transpose(interval_map[symbol] * interval_direction)
            curr_pitch = clamp_pitch_to_midi_range(next_pitch, MELODY_LOW_MIDI, MELODY_HIGH_MIDI)

            if random.random() < chromatic_prob:
                chunk_len = random.randint(1, chunk_limit)
                chromatic_step = random.choice([-1, 1])
                for _ in range(chunk_len):
                    if elapsed_ql >= target_ql - 1e-6:
                        break
                    chrom_pitch = curr_pitch.transpose(chromatic_step)
                    curr_pitch = clamp_pitch_to_midi_range(chrom_pitch, MELODY_LOW_MIDI, MELODY_HIGH_MIDI)
                    append_capped_note(curr_pitch, SIXTEENTH_QL)
            else:
                append_capped_note(curr_pitch, curr_ql)

    # Pad any leftover duration so melody_part matches exact measure count
    if target_ql - elapsed_ql > 1e-6:
        melody_part.append(note.Rest(duration=duration.Duration(round(target_ql - elapsed_ql, 4))))

    return melody_part


def symbols_to_chord_part(symbol_seq: str, num_measures: int = 8):
    """Generate closed 4-note diatonic C-major chord cells within C2..C4 (2 chords per 4/4 bar)."""
    c_scale_pitches = [
        pitch.Pitch(p) for p in [
            "C2", "D2", "E2", "F2", "G2", "A2", "B2",
            "C3", "D3", "E3", "F3", "G3", "A3", "B3",
            "C4",
        ]
    ]

    chord_part = stream.Part(id="Chords_4Note_C")
    chord_part.append(clef.BassClef())
    chord_part.append(meter.TimeSignature("4/4"))
    chord_part.append(key.Key("C"))

    active_symbols = [s for s in symbol_seq if s in {"A", "B", "C", "D", "E", "F", "G"}] or ["A"]
    root_idx = 0
    sym_cursor = 0

    for _ in range(num_measures):
        for _ in range(2):
            sym = active_symbols[sym_cursor % len(active_symbols)]
            sym_cursor += 1

            step_shift = 1 if sym in {"A", "C", "E"} else (-1 if sym == "G" else 2)
            root_idx = clamp_or_reflect_index(root_idx + step_shift, 7)

            closed_voicing = build_closed_chord_c2_c4(
                c_scale_pitches,
                root_idx=root_idx,
                low_midi=CHORD_LOW_MIDI,
                high_midi=CHORD_HIGH_MIDI,
                max_closed_span=7,
                num_voices=4,
            )
            chord_part.append(chord.Chord(closed_voicing, quarterLength=CHORD_QL))

    return chord_part


def main(num_measures: int = 8):
    # 1. Context-free stochastic L-system demonstration
    cf_rules_0 = {"A": ["B", "C"], "B": ["C"], "C": ["A"]}
    cf_rules_1 = {"A": ["C"], "B": ["A", "C"], "C": ["B"]}
    cf_out = run_l_system(["A"], [cf_rules_0, cf_rules_1], iterations=10, context_sensitive=False)
    print("Context-Free (10 iters):", "".join(cf_out))

    # 2. Context-sensitive L-system demonstration
    cs_rules = {
        (("A",), "B", ("C",)): ["A", "A", "B"],
        (("A",), "A", ("B",)): ["B", "C", "D"],
        (("B",), "C", ("D",)): ["D", "C", "A", "B"],
    }
    cs_out = run_l_system(["A", "B", "C"], cs_rules, iterations=13, context_sensitive=True)
    print("Context-Sensitive (13 iters):", "".join(cs_out))

    # 3. Musical symbol generation & aligned score assembly
    music_rules = {
        "A": "BXEGC",
        "B": "AEYGFD",
        "C": "AFGEGZBEGC",
        "D": "BGYDE",
        "G": "G",
    }
    music_seq = run_l_system("A", music_rules, iterations=8, context_sensitive=False)

    score = stream.Score(id="\"aethetics of thrift\"")
    score.metadata = metadata.Metadata(
        title="\"aethetics of thrift\"",
        composer="timeFromEpoch",
    )
    score.append(key.Key("C"))

    melody = symbols_to_melody_part(
        music_seq,
        start_pitch="C5",
        num_measures=num_measures,
        chromatic_prob=0.15,
        max_chunk_notes=4,
    )
    chords = symbols_to_chord_part(music_seq, num_measures=num_measures)

    score.insert(0, melody)
    score.insert(0, chords)
    score.show()


if __name__ == "__main__":
    main()