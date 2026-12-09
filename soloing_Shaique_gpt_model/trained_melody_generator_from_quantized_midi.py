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
BUFFER_MEASURES = 2                                         # 4.0s compute buffer
PLAYBACK_MEASURES = 8
FULL_TRADE_CYCLE_MEASURES = SOLO_MEASURES + ANALYSIS_MEASURES + PLAYBACK_MEASURES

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

encode_tokens = lambda tok_list: [token_to_id.get(t, token_to_id["<UNK>"]) for t in tok_list]
decode_tokens = lambda id_list: [id_to_token[int(i)] for i in id_list]


def _vel_bucket_token(amp_128):
    v = int(max(0, min(124, (int(amp_128 or 0) // 4) * 4)))
    return f"VEL_{v}"


def frames_payload_to_prompt_tokens(q_payload, subdivisions=8):
    """Converts a quantized frame JSON (e.g., val.json or midi.json) into structured prompt tokens."""
    frames = q_payload.get("frames", []) if isinstance(q_payload, dict) else q_payload
    subdiv = max(1, int((q_payload.get("quantize_subdivisions") if isinstance(q_payload, dict) else None) or subdivisions))
    step_beats = 1.0 / subdiv

    prompt = ["KEY_C", "SOLO_8M_START", "BAR_START"]
    active_note = None
    active_vel = 64
    note_steps = 0
    rest_steps = 0
    emitted_analysis_start = False
    emitted_buf_start = False

    def flush_rest():
        nonlocal rest_steps
        while rest_steps > 0:
            chunk = min(rest_steps, 32)
            prompt.append(f"REST_{chunk}")
            rest_steps -= chunk

    def flush_note():
        nonlocal note_steps
        if active_note is not None and note_steps > 0:
            flush_rest()
            prompt.append(f"PITCH_{active_note}")
            rem = note_steps
            while rem > 0:
                chunk = min(rem, 32)
                prompt.append(f"DUR_{chunk}")
                rem -= chunk
            prompt.append(f"VEL_{active_vel}")
            note_steps = 0

    for idx, qf in enumerate(frames):
        q_beat = float(qf.get("beat_120bpm", idx * step_beats))
        bar_idx = int(max(0.0, q_beat) // BEATS_PER_MEASURE)
        bar_in_cycle = bar_idx % FULL_TRADE_CYCLE_MEASURES

        if idx > 0 and bar_idx > int(
            max(0.0, float(frames[idx - 1].get("beat_120bpm", (idx - 1) * step_beats))) // BEATS_PER_MEASURE
        ):
            flush_note()
            flush_rest()
            prompt.extend(["BAR_END", "BAR_START"])
            if bar_in_cycle >= SOLO_MEASURES and not emitted_analysis_start:
                prompt.append("ANALYSIS_6M_START")
                emitted_analysis_start = True
            if bar_in_cycle >= (SOLO_MEASURES + ANALYSIS_MEASURES - BUFFER_MEASURES) and not emitted_buf_start:
                prompt.append("BUF_2M_START")
                emitted_buf_start = True

        note = qf.get("midi_note")
        vel = int(max(0, min(124, ((int(qf.get("amp_128") or 64)) // 4) * 4)))

        if note is not None:
            note = int(max(0, min(127, note)))
            if active_note == note:
                note_steps += 1
            else:
                flush_note()
                flush_rest()
                active_note = note
                active_vel = vel
                note_steps = 1
        else:
            if active_note is not None:
                flush_note()
            rest_steps += 1

    flush_note()
    flush_rest()
    prompt.extend(["BAR_END", "BUF_2M_END", "PLAYBACK_8M_START"])
    return prompt


def tokens_to_quantized_events(tokens, subdivisions=8):
    """Parses generated melody tokens into structured note/rest/bar events."""
    step_beats = 1.0 / max(1, int(subdivisions))
    cur_beat = 0.0
    cur_bar = 0
    pending_pitch = None
    pending_dur_steps = 0
    pending_vel = 64
    events = []

    for tok in tokens:
        if tok == "BAR_START":
            cur_bar += 1
        elif tok.startswith("REST_"):
            try:
                steps = int(tok.split("_", 1)[1])
                cur_beat += steps * step_beats
            except ValueError:
                pass
        elif tok.startswith("PITCH_"):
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
                    "amp_128": pending_vel,
                })
                cur_beat += dur_beats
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
            "amp_128": pending_vel,
        })

    return events



## 2. GPT MODEL DEFINITION (MATCHING TRAINED MELODY GENERATOR)
class Head(nn.Module):
    def __init__(self, emb_dim, block_sz, head_size, drop_rate):
        super().__init__()
        self.key = nn.Linear(emb_dim, head_size, bias=False)
        self.query = nn.Linear(emb_dim, head_size, bias=False)
        self.value = nn.Linear(emb_dim, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_sz, block_sz)))
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x):
        _, T, _ = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, block_sz, num_heads, head_size, drop_rate):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(emb_dim, block_sz, head_size, drop_rate) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(head_size * num_heads, emb_dim)
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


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
    def __init__(self, emb_dim, block_sz, num_heads, drop_rate):
        super().__init__()
        head_size = emb_dim // num_heads
        self.ln1 = nn.LayerNorm(emb_dim)
        self.sa = MultiHeadAttention(emb_dim, block_sz, num_heads, head_size, drop_rate)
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
            *[Block(emb_dim, block_sz, num_heads, drop_rate) for _ in range(num_layers)]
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
        amp_enabled=False,
        amp_dtype=torch.float16,
    ):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = index[:, -self.block_size :]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits = self(idx_cond)
            next_logits = logits[:, -1, :].float() / max(temperature, 1e-6)
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits = torch.where(
                    next_logits < v[:, [-1]],
                    torch.full_like(next_logits, float("-inf")),
                    next_logits,
                )
            probs = F.softmax(next_logits, dim=-1)
            index_next = torch.multinomial(probs, num_samples=1)
            index = torch.cat((index, index_next), dim=1)
        return index



## 3. RESIDENT MELODY GENERATOR ENGINE (LOADED FROM TRAINED solo_bot_c_8m_2buf.pt)
class MelodyGeneratorEngine:
    def __init__(self, ckpt_path, device=None, use_amp=True):
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: '{ckpt_path}'")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        ckpt_data = torch.load(ckpt_path, map_location=self.device)
        self.ckpt_step = None
        self.ckpt_elapsed_sec = None

        if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data:
            state_dict = ckpt_data["model_state_dict"]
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
        top_k=0,
    ):
        if not prompt_tokens:
            prompt_tokens = ["KEY_C", "SOLO_8M_START", "BAR_START"]
        ids = torch.tensor([encode_tokens(prompt_tokens)], dtype=torch.long, device=self.device)
        out_ids = self.model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            amp_enabled=self.use_amp,
            amp_dtype=self.amp_dtype,
        )[0].tolist()
        return decode_tokens(out_ids)

    def generate_from_frames_json(
        self,
        q_payload,
        max_new_tokens=256,
        temperature=0.8,
        top_k=0,
    ):
        subdiv = int((q_payload.get("quantize_subdivisions") if isinstance(q_payload, dict) else None) or 8)
        prompt_tokens = frames_payload_to_prompt_tokens(q_payload, subdivisions=subdiv)
        all_tokens = self.generate_from_tokens(
            prompt_tokens,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        generated_only = all_tokens[len(prompt_tokens) :]
        events = tokens_to_quantized_events(generated_only, subdivisions=subdiv)
        return {
            "key": TARGET_KEY,
            "bpm": float((q_payload.get("bpm") if isinstance(q_payload, dict) else None) or BPM),
            "ckpt_step": self.ckpt_step,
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
        description="Generate Quantized 8m Key-of-C Melody from Trained solo_bot_c_8m_2buf.pt"
    )
    parser.add_argument("-ckpt", type=str, default="solo_bot_c_8m_2buf.pt", help="Trained .pt checkpoint")
    parser.add_argument("-in_json", type=str, default="", help="Optional quantized input JSON (e.g., val.json)")
    parser.add_argument("-in_tokens", type=str, default="", help="Optional prompt token file (e.g., val_tokens.txt)")
    parser.add_argument("-seed_tokens", type=int, default=64, help="Number of leading tokens when reading -in_tokens")
    parser.add_argument("-out_json", type=str, default="generated_melody_q.json", help="Output JSON path")
    parser.add_argument("-out_tokens", type=str, default="", help="Optional output .txt path for generated tokens")
    parser.add_argument("-max_new_tokens", type=int, default=256, help="Number of tokens to generate")
    parser.add_argument("-temperature", type=float, default=0.8, help="Sampling temperature (default: 0.8)")
    parser.add_argument("-top_k", type=int, default=40, help="Top-k token filter (0 = disabled, default: 40)")
    parser.add_argument("-no_amp", action="store_true", help="Disable CUDA AMP during inference")
    args, _ = parser.parse_known_args()

    t0 = time.perf_counter()
    engine = MelodyGeneratorEngine(args.ckpt, use_amp=not args.no_amp)
    print(
        f"Loaded '{args.ckpt}' on {engine.device} "
        f"(step={engine.ckpt_step}, prior_elapsed={engine.ckpt_elapsed_sec}s)"
    )

    if args.in_json:
        with open(args.in_json, "r", encoding="utf-8") as f:
            q_payload = json.load(f)
        payload = engine.generate_from_frames_json(
            q_payload,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        if args.out_tokens:
            tok_dir = os.path.dirname(args.out_tokens)
            if tok_dir:
                os.makedirs(tok_dir, exist_ok=True)
            with open(args.out_tokens, "w", encoding="utf-8") as tf:
                tf.write(" ".join(payload["generated_tokens"]) + "\n")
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
            prompt_toks = ["KEY_C", "SOLO_8M_START", "BAR_START"]

        out_toks = engine.generate_from_tokens(
            prompt_toks,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        generated_only = out_toks[len(prompt_toks) :]
        if args.out_tokens:
            tok_dir = os.path.dirname(args.out_tokens)
            if tok_dir:
                os.makedirs(tok_dir, exist_ok=True)
            with open(args.out_tokens, "w", encoding="utf-8") as tf:
                tf.write(" ".join(generated_only) + "\n")
        dt = time.perf_counter() - t0
        print(f"Generated {len(generated_only)} new tokens ({len(out_toks)} total) in {dt*1000:.1f} ms")
        print(" ".join(generated_only[:128]))


if __name__ == "__main__":
    main()
