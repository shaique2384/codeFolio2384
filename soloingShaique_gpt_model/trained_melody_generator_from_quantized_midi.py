"""Inference engine for quantized 16m trading-cycle melody checkpoints (sdpa_dur_v2)."""

import argparse
import json
import os
import time
import torch
import torch.nn as nn
from torch.nn import functional as F


## 1. CONSTANTS & VOCABULARY (8M SOLO / 6M ANALYSIS / 2M BUFFER / 8M PLAYBACK)
BPM = 120.0
SECONDS_PER_BEAT = 60.0 / BPM
BEATS_PER_MEASURE = 4
SECONDS_PER_MEASURE = BEATS_PER_MEASURE * SECONDS_PER_BEAT  # 2.0s at 120 BPM

SOLO_MEASURES = 8
ANALYSIS_MEASURES = 6
BUFFER_MEASURES = 2  # 4.0s compute buffer
PLAYBACK_MEASURES = 8
FULL_TRADE_CYCLE_MEASURES = SOLO_MEASURES + PLAYBACK_MEASURES

SOLO_QUARTERS = SOLO_MEASURES * BEATS_PER_MEASURE
ANALYSIS_QUARTERS = ANALYSIS_MEASURES * BEATS_PER_MEASURE
BUFFER_QUARTERS = BUFFER_MEASURES * BEATS_PER_MEASURE
PLAYBACK_QUARTERS = PLAYBACK_MEASURES * BEATS_PER_MEASURE
TARGET_KEY = "C"

PITCH_TOKENS = [f"PITCH_{m}" for m in range(128)]
REST_TOKENS = [f"REST_{d}" for d in range(1, 33)]
DUR_TOKENS = [f"DUR_{d}" for d in range(1, 33)]
VEL_TOKENS = [f"VEL_{v}" for v in range(0, 128, 4)]
STRUCT_TOKENS = [
    "<PAD>",
    "<UNK>",
    "KEY_C",
    "SOLO_8M_START",
    "SOLO_8M_END",
    "ANALYSIS_6M_START",
    "ANALYSIS_6M_END",
    "BUF_2M_START",
    "BUF_2M_END",
    "PLAYBACK_8M_START",
    "PLAYBACK_8M_END",
    "BAR_START",
    "BAR_END",
]

vocab = STRUCT_TOKENS + PITCH_TOKENS + REST_TOKENS + DUR_TOKENS + VEL_TOKENS
vocab_size = len(vocab)
token_to_id = {tok: i for i, tok in enumerate(vocab)}
id_to_token = {i: tok for i, tok in enumerate(vocab)}
PAD_ID = token_to_id["<PAD>"]
STRUCT_IDS = {token_to_id[t] for t in STRUCT_TOKENS if t not in {"<PAD>", "<UNK>"}}

encode_tokens = lambda tok_list: [token_to_id.get(t, token_to_id["<UNK>"]) for t in tok_list]
decode_tokens = lambda id_list: [id_to_token[int(i)] for i in id_list]


def _atomic_write_text(path, content):
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp_path, path)


def frames_payload_to_prompt_tokens(q_payload, subdivisions=8, solo_only=True):
    """Converts quantized frame JSON into structured tokens matching sdpa_dur_v2 training."""
    frames = q_payload.get("frames", []) if isinstance(q_payload, dict) else q_payload
    if not isinstance(frames, list):
        raise ValueError("Expected 'frames' to be a list of frame dicts.")

    subdiv = max(
        1,
        int((q_payload.get("quantize_subdivisions") if isinstance(q_payload, dict) else None) or subdivisions),
    )
    step_beats = 1.0 / subdiv

    prompt = []
    prev_measure = None
    prev_phase = None
    in_bar = False
    rest_count = 0
    active_note = None  # (midi_note, vel_bucket, dur_count)
    emitted_key = False
    seen_solo_measures = 0

    def flush_rests():
        nonlocal rest_count
        while rest_count > 0:
            chunk = min(rest_count, 32)
            prompt.append(f"REST_{chunk}")
            rest_count -= chunk

    def flush_note():
        nonlocal active_note
        if active_note is not None:
            pitch, vel, dur = active_note
            while dur > 0:
                chunk = min(dur, 32)
                prompt.extend([f"PITCH_{pitch}", f"DUR_{chunk}", f"VEL_{vel}"])
                dur -= chunk
            active_note = None

    def close_phase(phase_name):
        if phase_name == "HUMAN_SOLO_8M_ANALYZE_6M":
            prompt.extend(["ANALYSIS_6M_END", "BUF_2M_START", "BUF_2M_END", "SOLO_8M_END"])
        elif phase_name == "HUMAN_SOLO_8M_COMPUTE_2M":
            prompt.extend(["BUF_2M_END", "SOLO_8M_END"])
        elif phase_name == "MODEL_PLAYBACK_8M":
            prompt.append("PLAYBACK_8M_END")

    for idx, fr in enumerate(frames):
        m_idx = fr.get("measure_idx")
        if m_idx is None:
            q_beat = float(fr.get("beat_120bpm", idx * step_beats))
            m_idx = int(max(0.0, q_beat) // BEATS_PER_MEASURE)

        phase = fr.get("trade_phase")
        if phase is None:
            bar_in_cycle = m_idx % FULL_TRADE_CYCLE_MEASURES
            if bar_in_cycle < ANALYSIS_MEASURES:
                phase = "HUMAN_SOLO_8M_ANALYZE_6M"
            elif bar_in_cycle < SOLO_MEASURES:
                phase = "HUMAN_SOLO_8M_COMPUTE_2M"
            else:
                phase = "MODEL_PLAYBACK_8M"

        # Stop cleanly right before MODEL_PLAYBACK_8M when extracting a single 8m solo prompt
        if solo_only and phase == "MODEL_PLAYBACK_8M" and seen_solo_measures > 0:
            break

        if m_idx != prev_measure:
            flush_rests()
            flush_note()
            if in_bar:
                prompt.append("BAR_END")
                in_bar = False

            if solo_only and seen_solo_measures >= SOLO_MEASURES:
                break

            if phase != prev_phase:
                if prev_phase == "HUMAN_SOLO_8M_COMPUTE_2M":
                    prompt.extend(["BUF_2M_END", "SOLO_8M_END"])
                elif prev_phase == "MODEL_PLAYBACK_8M":
                    prompt.append("PLAYBACK_8M_END")

                if phase == "HUMAN_SOLO_8M_ANALYZE_6M":
                    prompt.extend(["KEY_C", "SOLO_8M_START", "ANALYSIS_6M_START"])
                    emitted_key = True
                elif phase == "HUMAN_SOLO_8M_COMPUTE_2M":
                    prompt.extend(["ANALYSIS_6M_END", "BUF_2M_START"])
                elif phase == "MODEL_PLAYBACK_8M":
                    prompt.append("PLAYBACK_8M_START")

            if not emitted_key:
                prompt.append("KEY_C")
                emitted_key = True

            prompt.append("BAR_START")
            in_bar = True
            seen_solo_measures += 1

        prev_measure = m_idx
        prev_phase = phase

        midi_note = fr.get("midi_note")
        amp_128 = int(fr.get("amp_128", 0) or 0)
        if midi_note is not None and amp_128 > 0:
            flush_rests()
            pitch = int(max(0, min(127, int(midi_note))))
            vel_bucket = min(124, max(0, (amp_128 // 4) * 4))
            if active_note is not None and active_note[0] == pitch and active_note[1] == vel_bucket:
                active_note = (pitch, vel_bucket, active_note[2] + 1)
            else:
                flush_note()
                active_note = (pitch, vel_bucket, 1)
        else:
            flush_note()
            rest_count += 1

    flush_rests()
    flush_note()
    if in_bar:
        prompt.append("BAR_END")

    # Close whichever phase was actually active and transition into PLAYBACK_8M_START
    if prompt and prompt[-1] != "PLAYBACK_8M_START":
        close_phase(prev_phase)
        prompt.append("PLAYBACK_8M_START")

    if not prompt:
        prompt = ["KEY_C", "SOLO_8M_START", "ANALYSIS_6M_START", "BAR_START"]

    return prompt


def tokens_to_quantized_events(tokens, subdivisions=8, scale_vel_127=False):
    """Parses generated melody tokens into structured note/rest/bar events."""
    step_beats = 1.0 / max(1, int(subdivisions))
    cur_beat = 0.0
    cur_bar = 0
    pending_pitch = None
    pending_dur_steps = 0
    pending_vel = 64
    events = []

    def format_vel(vel_bucket):
        if not scale_vel_127:
            return vel_bucket
        # Map 0..124 bucket center to 1..127 MIDI velocity range
        return max(1, min(127, vel_bucket + 2))

    def commit_note():
        nonlocal cur_beat
        if pending_pitch is not None and pending_dur_steps > 0:
            dur_beats = pending_dur_steps * step_beats
            events.append({
                "bar": cur_bar,
                "beat_120bpm": round(cur_beat, 6),
                "time_sec": round(cur_beat * SECONDS_PER_BEAT, 6),
                "midi_note": pending_pitch,
                "dur_steps": pending_dur_steps,
                "dur_beats": round(dur_beats, 6),
                "dur_sec": round(dur_beats * SECONDS_PER_BEAT, 6),
                "amp_128": format_vel(pending_vel),
            })
            cur_beat += dur_beats

    for tok in tokens:
        if tok == "PLAYBACK_8M_END":
            break
        if tok == "BAR_START":
            cur_bar += 1
        elif tok.startswith("REST_"):
            try:
                steps = int(tok.split("_", 1)[1])
                cur_beat += steps * step_beats
            except ValueError:
                pass
        elif tok.startswith("PITCH_"):
            commit_note()
            try:
                pending_pitch = int(tok.split("_", 1)[1])
                pending_dur_steps = 0
            except ValueError:
                pending_pitch = None
        elif tok.startswith("DUR_"):
            try:
                pending_dur_steps += int(tok.split("_", 1)[1])
            except ValueError:
                pass
        elif tok.startswith("VEL_"):
            try:
                pending_vel = int(tok.split("_", 1)[1])
            except ValueError:
                pass

    commit_note()
    return events


## 2. GPT MODEL DEFINITION (MATCHING sdpa_dur_v2)
class CausalSelfAttention(nn.Module):
    def __init__(self, emb_dim, num_heads, drop_rate):
        super().__init__()
        assert emb_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.drop_rate = drop_rate
        self.c_attn = nn.Linear(emb_dim, 3 * emb_dim, bias=False)
        self.c_proj = nn.Linear(emb_dim, emb_dim)
        self.resid_dropout = nn.Dropout(drop_rate)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.drop_rate if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class FeedForward(nn.Module):
    def __init__(self, emb_dim, drop_rate):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.Dropout(drop_rate),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, emb_dim, num_heads, drop_rate):
        super().__init__()
        self.ln1 = nn.LayerNorm(emb_dim)
        self.sa = CausalSelfAttention(emb_dim, num_heads, drop_rate)
        self.ln2 = nn.LayerNorm(emb_dim)
        self.ffwd = FeedForward(emb_dim, drop_rate)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_sz, emb_dim, block_sz, num_layers, num_heads, drop_rate=0.0):
        super().__init__()
        self.block_size = block_sz
        self.token_embedding_table = nn.Embedding(vocab_sz, emb_dim)
        self.position_embedding_table = nn.Embedding(block_sz, emb_dim)
        self.blocks = nn.Sequential(
            *[Block(emb_dim, num_heads, drop_rate) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(emb_dim)
        self.lm_head = nn.Linear(emb_dim, vocab_sz)

    def forward(self, index):
        _, T = index.shape
        if T > self.block_size:
            index = index[:, -self.block_size :]
            T = index.shape[1]
        tok_embd = self.token_embedding_table(index)
        pos_embd = self.position_embedding_table(torch.arange(T, device=index.device))
        x = tok_embd + pos_embd
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        index,
        max_new_tokens,
        temperature=0.8,
        top_k=0,
        top_p=0.92,
        rep_penalty=1.05,
        rep_window=16,
        stop_token_id=None,
        amp_enabled=False,
        amp_dtype=torch.float16,
    ):
        self.eval()
        batch_sz = index.shape[0]
        finished = torch.zeros(batch_sz, dtype=torch.bool, device=index.device)

        for _ in range(max_new_tokens):
            idx_cond = index[:, -self.block_size :]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits = self(idx_cond)
            next_logits = logits[:, -1, :].float()

            if rep_penalty > 1.0 and rep_window > 0:
                recent = index[:, -rep_window:]
                for b in range(batch_sz):
                    if finished[b]:
                        continue
                    for tok_id in torch.unique(recent[b]):
                        tid = int(tok_id.item())
                        if tid in STRUCT_IDS or tid == PAD_ID:
                            continue
                        val = next_logits[b, tid]
                        next_logits[b, tid] = val / rep_penalty if val > 0 else val * rep_penalty

            next_logits = next_logits / max(temperature, 1e-6)

            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                v, _ = torch.topk(next_logits, k, dim=-1)
                next_logits = next_logits.masked_fill(next_logits < v[:, [-1]], float("-inf"))

            probs = F.softmax(next_logits, dim=-1)

            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                mask = cum_probs > top_p
                mask[..., 0] = False
                sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                sampled = torch.multinomial(sorted_probs, num_samples=1)
                index_next = torch.gather(sorted_idx, -1, sampled)
            else:
                index_next = torch.multinomial(probs, num_samples=1)

            if stop_token_id is not None:
                index_next = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(index_next, PAD_ID),
                    index_next,
                )
                finished = finished | (index_next.squeeze(1) == stop_token_id)

            index = torch.cat((index, index_next), dim=1)
            if stop_token_id is not None and torch.all(finished):
                break
        return index


## 3. RESIDENT MELODY GENERATOR ENGINE
class MelodyGeneratorEngine:
    def __init__(self, ckpt_path, device=None, use_amp=True):
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: '{ckpt_path}'")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        ckpt_data = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.ckpt_step = None
        self.ckpt_elapsed_sec = None
        self.ckpt_arch = None

        if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data:
            state_dict = ckpt_data["model_state_dict"]
            self.ckpt_arch = ckpt_data.get("arch")
            self.ckpt_step = ckpt_data.get("step")
            self.ckpt_elapsed_sec = ckpt_data.get("elapsed_sec")
            ckpt_vocab_size = int(ckpt_data.get("vocab_size", vocab_size))
            block_sz = int(ckpt_data.get("block_size", 128))
            emb_dim = int(ckpt_data.get("n_embd", 512))
            num_layers = int(ckpt_data.get("n_layer", 10))
            num_heads = int(ckpt_data.get("n_head", 8))
        else:
            state_dict = ckpt_data
            ckpt_vocab_size = vocab_size
            block_sz = 128
            emb_dim = 512
            num_layers = 10
            num_heads = 8

        if self.ckpt_arch not in (None, "sdpa_dur_v2"):
            raise ValueError(
                f"Checkpoint '{ckpt_path}' has arch='{self.ckpt_arch}', expected 'sdpa_dur_v2'."
            )

        self.model = GPTLanguageModel(
            vocab_sz=ckpt_vocab_size,
            emb_dim=emb_dim,
            block_sz=block_sz,
            num_layers=num_layers,
            num_heads=num_heads,
            drop_rate=0.0,
        ).to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.use_amp = bool(use_amp) and (self.device == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )

    def generate_from_tokens(
        self,
        prompt_tokens,
        max_new_tokens=256,
        temperature=0.8,
        top_k=40,
        top_p=0.92,
        rep_penalty=1.05,
        rep_window=16,
        stop_on_playback_end=True,
    ):
        if not prompt_tokens:
            prompt_tokens = ["KEY_C", "SOLO_8M_START", "ANALYSIS_6M_START", "BAR_START"]
        prompt_len = len(prompt_tokens)
        ids = torch.tensor([encode_tokens(prompt_tokens)], dtype=torch.long, device=self.device)
        stop_id = token_to_id["PLAYBACK_8M_END"] if stop_on_playback_end else None
        out_ids = self.model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            rep_penalty=rep_penalty,
            rep_window=rep_window,
            stop_token_id=stop_id,
            amp_enabled=self.use_amp,
            amp_dtype=self.amp_dtype,
        )[0].tolist()
        prefix_tokens = decode_tokens(out_ids[:prompt_len])
        generated_tokens = decode_tokens(out_ids[prompt_len:])
        while generated_tokens and generated_tokens[-1] == "<PAD>":
            generated_tokens.pop()
        return prefix_tokens + generated_tokens, generated_tokens

    def generate_from_frames_json(
        self,
        q_payload,
        max_new_tokens=256,
        temperature=0.8,
        top_k=40,
        top_p=0.92,
        rep_penalty=1.05,
        rep_window=16,
        stop_on_playback_end=True,
        scale_vel_127=False,
    ):
        subdiv = int((q_payload.get("quantize_subdivisions") if isinstance(q_payload, dict) else None) or 8)
        prompt_tokens = frames_payload_to_prompt_tokens(q_payload, subdivisions=subdiv, solo_only=True)
        _, generated_only = self.generate_from_tokens(
            prompt_tokens,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            rep_penalty=rep_penalty,
            rep_window=rep_window,
            stop_on_playback_end=stop_on_playback_end,
        )
        events = tokens_to_quantized_events(
            generated_only, subdivisions=subdiv, scale_vel_127=scale_vel_127
        )
        return {
            "key": TARGET_KEY,
            "bpm": float((q_payload.get("bpm") if isinstance(q_payload, dict) else None) or BPM),
            "ckpt_step": self.ckpt_step,
            "ckpt_arch": self.ckpt_arch,
            "solo_measures": SOLO_MEASURES,
            "analysis_measures": ANALYSIS_MEASURES,
            "buffer_measures": BUFFER_MEASURES,
            "playback_measures": PLAYBACK_MEASURES,
            "quantized": True,
            "quantize_subdivisions": subdiv,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_only,
            "events": events,
        }


## 4. CLI ENTRYPOINT FOR POST-TRAINING GENERATION
def main():
    parser = argparse.ArgumentParser(
        description="Generate Quantized 8m Key-of-C Melody from Trained solo_bot_c_8m_2buf_v2.pt"
    )
    parser.add_argument("-ckpt", type=str, default="solo_bot_c_8m_2buf_v2.pt", help="Trained .pt checkpoint")
    parser.add_argument("-in_json", type=str, default="", help="Optional quantized input JSON (e.g., val.json)")
    parser.add_argument("-in_tokens", type=str, default="", help="Optional prompt token file (e.g., val_tokens.txt)")
    parser.add_argument("-seed_tokens", type=int, default=64, help="Number of leading tokens when reading -in_tokens")
    parser.add_argument("-out_json", type=str, default="generated_melody_q.json", help="Output JSON path")
    parser.add_argument("-out_tokens", type=str, default="", help="Optional output .txt path for generated tokens")
    parser.add_argument("-max_new_tokens", type=int, default=256, help="Number of tokens to generate")
    parser.add_argument("-temperature", type=float, default=0.8, help="Sampling temperature (default: 0.8)")
    parser.add_argument("-top_k", type=int, default=40, help="Top-k token filter (0 = disabled, default: 40)")
    parser.add_argument("-top_p", type=float, default=0.92, help="Nucleus top-p cutoff (1.0 = disabled)")
    parser.add_argument("-rep_penalty", type=float, default=1.05, help="Repetition penalty (1.0 = disabled)")
    parser.add_argument("-rep_window", type=int, default=16, help="Window for repetition penalty")
    parser.add_argument("--no-stop-end", action="store_true", help="Do not stop early on PLAYBACK_8M_END")
    parser.add_argument("--scale-vel-127", action="store_true", help="Map VEL_0..124 buckets to 1..127 MIDI range")
    parser.add_argument("-no_amp", action="store_true", help="Disable CUDA AMP during inference")
    args, _ = parser.parse_known_args()

    stop_on_end = not args.no_stop_end
    t0 = time.perf_counter()
    engine = MelodyGeneratorEngine(args.ckpt, use_amp=not args.no_amp)
    print(
        f"Loaded '{args.ckpt}' on {engine.device} "
        f"(arch={engine.ckpt_arch}, step={engine.ckpt_step}, prior_elapsed={engine.ckpt_elapsed_sec}s)"
    )

    if args.in_json:
        with open(args.in_json, "r", encoding="utf-8") as f:
            q_payload = json.load(f)
        payload = engine.generate_from_frames_json(
            q_payload,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            rep_window=args.rep_window,
            stop_on_playback_end=stop_on_end,
            scale_vel_127=args.scale_vel_127,
        )
        _atomic_write_text(args.out_json, json.dumps(payload, indent=2) + "\n")
        if args.out_tokens:
            _atomic_write_text(args.out_tokens, " ".join(payload["generated_tokens"]) + "\n")
        dt = time.perf_counter() - t0
        print(
            f"Generated {len(payload['generated_tokens'])} tokens ({len(payload['events'])} note events) "
            f"in {dt*1000:.1f} ms -> {args.out_json}"
        )
    else:
        if args.in_tokens:
            with open(args.in_tokens, "r", encoding="utf-8") as f:
                all_toks = f.read().split()
            prompt_toks = all_toks[: max(1, args.seed_tokens)]
        else:
            prompt_toks = ["KEY_C", "SOLO_8M_START", "ANALYSIS_6M_START", "BAR_START"]

        out_toks, generated_only = engine.generate_from_tokens(
            prompt_toks,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            rep_window=args.rep_window,
            stop_on_playback_end=stop_on_end,
        )
        if args.out_tokens:
            _atomic_write_text(args.out_tokens, " ".join(generated_only) + "\n")
        dt = time.perf_counter() - t0
        print(f"Generated {len(generated_only)} new tokens ({len(out_toks)} total) in {dt*1000:.1f} ms")
        print(" ".join(generated_only[:128]))


if __name__ == "__main__":
    main()

'''
python trained_melody_generator_from_quantized_midi.py \
  -ckpt solo_bot_c_8m_2buf_v2.pt \
  -in_json val.json \
  -out_json test_playback.json \
  --scale-vel-127

'''
