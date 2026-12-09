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

PITCH_TOKENS = [f"PITCH_{m}" for m in range(128)] + ["PITCH_SILENCE"]
VEL_TOKENS = [f"VEL_{v}" for v in range(0, 128, 4)]
OFFSET_TOKENS = [f"OFF_{idx}" for idx in range(33)]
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

STRUCT_TOKEN_SET = set(STRUCT_TOKENS) - {"<PAD>", "<UNK>"}

vocab = STRUCT_TOKENS + PITCH_TOKENS + VEL_TOKENS + OFFSET_TOKENS
vocab_size = len(vocab)
token_to_id = {tok: i for i, tok in enumerate(vocab)}
id_to_token = {i: tok for i, tok in enumerate(vocab)}

encode_tokens = lambda tok_list: [token_to_id.get(t, token_to_id["<UNK>"]) for t in tok_list]
decode_tokens = lambda id_list: [id_to_token[int(i)] for i in id_list]


def _vel_bucket_token(amp_128):
    v = int(max(0, min(124, (int(amp_128 or 0) // 4) * 4)))
    return f"VEL_{v}"


def _offset_bucket_token(q_beat, raw_beat, subdivisions=8):
    step_beats = 1.0 / max(1, int(subdivisions))
    rel_steps = int(round((float(raw_beat or 0.0) - float(q_beat or 0.0)) / step_beats))
    clamped = max(-16, min(16, rel_steps)) + 16
    return f"OFF_{clamped}"


def _structural_marker_for_frame(i, q_beat, prev_measure_idx):
    measure_idx = int(max(0.0, q_beat) // BEATS_PER_MEASURE)
    beat_in_bar = float(max(0.0, q_beat) % BEATS_PER_MEASURE)
    bar_in_cycle = measure_idx % FULL_TRADE_CYCLE_MEASURES

    if i == 0:
        return "KEY_C"
    if measure_idx != prev_measure_idx:
        if bar_in_cycle == 0 and beat_in_bar < 0.05:
            return "SOLO_8M_START"
        if bar_in_cycle == SOLO_MEASURES and beat_in_bar < 0.05:
            return "ANALYSIS_6M_START"
        if bar_in_cycle == (SOLO_MEASURES + ANALYSIS_MEASURES - BUFFER_MEASURES) and beat_in_bar < 0.05:
            return "BUF_2M_START"
        if bar_in_cycle == (SOLO_MEASURES + ANALYSIS_MEASURES) and beat_in_bar < 0.05:
            return "PLAYBACK_8M_START"
        return "BAR_START"
    return None


def parse_unquantized_token(tok, q_beat, subdivisions=8):
    """Converts a predicted unquantized token back into pitch, velocity, and beat offset."""
    step_beats = 1.0 / max(1, int(subdivisions))
    if tok == "PITCH_SILENCE":
        return {"midi_note": None}
    if tok.startswith("PITCH_"):
        try:
            return {"midi_note": int(tok.split("_", 1)[1])}
        except ValueError:
            return None
    if tok.startswith("VEL_"):
        try:
            return {"amp_128": int(tok.split("_", 1)[1])}
        except ValueError:
            return None
    if tok.startswith("OFF_"):
        try:
            bucket = int(tok.split("_", 1)[1])
            rel_steps = bucket - 16
            offset_beats = rel_steps * step_beats
            return {
                "offset_steps": rel_steps,
                "offset_beats": round(offset_beats, 6),
                "humanized_beat_120bpm": round(q_beat + offset_beats, 6),
                "humanized_time_sec": round((q_beat + offset_beats) * SECONDS_PER_BEAT, 6),
            }
        except ValueError:
            return None
    return None



## 2. GPT MODEL DEFINITION (MUST MATCH CHECKPOINT ARCHITECTURE)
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
        self.vocab_size = vocab_sz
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
            raise ValueError(f"Sequence length T={T} exceeds model block_size={self.block_size}.")
        tok_embd = self.token_embedding_table(index)
        pos_embd = self.position_embedding_table(torch.arange(T, device=index.device))
        x = tok_embd + pos_embd
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.inference_mode()
    def humanize_ids(self, seq_ids, temperature=0.8, amp_enabled=False, amp_dtype=torch.float16):
        if seq_ids.numel() == 0:
            return seq_ids
        self.eval()
        idx_cond = seq_ids[:, -self.block_size :]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = self(idx_cond)
        scaled = logits.float() / max(temperature, 1e-6)
        probs = F.softmax(scaled, dim=-1)
        sampled = torch.multinomial(probs.view(-1, self.vocab_size), num_samples=1)
        return sampled.view(seq_ids.shape[0], -1)



## 3. RESIDENT UNQUANTIZER ENGINE
class UnquantizerEngine:
    def __init__(self, ckpt_path, device=None, use_amp=True):
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: '{ckpt_path}'")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        ckpt_data = torch.load(ckpt_path, map_location=self.device)
        if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data:
            state_dict = ckpt_data["model_state_dict"]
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

    def humanize_tokens(self, q_tokens, temperature=0.8):
        if not q_tokens:
            return []
        ids = torch.tensor([encode_tokens(q_tokens)], dtype=torch.long, device=self.device)
        out_ids = self.model.humanize_ids(
            ids,
            temperature=temperature,
            amp_enabled=self.use_amp,
            amp_dtype=self.amp_dtype,
        )[0].tolist()
        return decode_tokens(out_ids)

    def humanize_frames_payload(self, q_payload, temperature=0.8):
        """Takes a quantized frame JSON payload and returns humanized frames + token stream."""
        frames = q_payload.get("frames", [])
        subdiv = int(q_payload.get("quantize_subdivisions") or 8)

        q_tokens = []
        prev_measure_idx = -1
        for i, qf in enumerate(frames):
            q_beat = float(qf.get("beat_120bpm", 0.0))
            measure_idx = int(max(0.0, q_beat) // BEATS_PER_MEASURE)
            marker = _structural_marker_for_frame(i, q_beat, prev_measure_idx)
            prev_measure_idx = measure_idx
            if marker is not None:
                q_tokens.append(marker)

            q_note = qf.get("midi_note")
            p_tok = f"PITCH_{int(q_note)}" if q_note is not None else "PITCH_SILENCE"
            v_tok = _vel_bucket_token(qf.get("amp_128", 0))
            q_tokens.extend([p_tok, v_tok, "<PAD>"])

        blk = self.model.block_size
        pred_tokens = []
        for start in range(0, len(q_tokens), blk):
            chunk = q_tokens[start : start + blk]
            pred_tokens.extend(self.humanize_tokens(chunk, temperature=temperature))

        humanized_frames = []
        cursor = 0
        for qf in frames:
            q_beat = float(qf.get("beat_120bpm", 0.0))
            hf = dict(qf)
            hf["quantized"] = False
            hf["humanized_from_quantized"] = True

            while cursor < len(pred_tokens) and (
                pred_tokens[cursor] in STRUCT_TOKEN_SET or pred_tokens[cursor] in {"<PAD>", "<UNK>"}
            ):
                cursor += 1

            triple = pred_tokens[cursor : cursor + 3]
            cursor += 3

            for tok in triple:
                parsed = parse_unquantized_token(tok, q_beat, subdivisions=subdiv)
                if parsed:
                    hf.update(parsed)

            humanized_frames.append(hf)

        return {
            "source_file": q_payload.get("source_file", "quantized_input.json"),
            "bpm": float(q_payload.get("bpm", BPM)),
            "key": TARGET_KEY,
            "solo_measures": SOLO_MEASURES,
            "analysis_measures": ANALYSIS_MEASURES,
            "buffer_measures": BUFFER_MEASURES,
            "playback_measures": PLAYBACK_MEASURES,
            "quantized": False,
            "humanized_from_quantized": True,
            "quantize_subdivisions": subdiv,
            "predicted_tokens": pred_tokens,
            "frames": humanized_frames,
        }



## 4. CLI ENTRYPOINT FOR POST-TRAINING INFERENCE
def main():
    parser = argparse.ArgumentParser(
        description="Run Trained Unquantizer GPT on Quantized Melody Tokens or JSON (8m Solo / 6m Analysis / 2m Buffer / 8m Playback)"
    )
    parser.add_argument("-ckpt", type=str, default="unquantizer_c_8m_2buf.pt", help="Trained .pt checkpoint")
    parser.add_argument("-in_json", type=str, default="", help="Input quantized frame JSON (e.g., midi.json)")
    parser.add_argument("-in_tokens", type=str, default="", help="Optional input space-separated quantized tokens file")
    parser.add_argument("-out_json", type=str, default="unquantized_out.json", help="Output humanized JSON path")
    parser.add_argument("-temperature", type=float, default=0.8, help="Sampling temperature (0.0-1.5)")
    parser.add_argument("-no_amp", action="store_true", help="Disable CUDA AMP during inference")
    args = parser.parse_args()

    t0 = time.perf_counter()
    engine = UnquantizerEngine(args.ckpt, use_amp=not args.no_amp)

    if args.in_json:
        with open(args.in_json, "r", encoding="utf-8") as f:
            q_payload = json.load(f)
        result = engine.humanize_frames_payload(q_payload, temperature=args.temperature)
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        dt = time.perf_counter() - t0
        print(f"Humanized {len(result['frames'])} frames in {dt*1000:.1f} ms -> {args.out_json}")
    elif args.in_tokens:
        with open(args.in_tokens, "r", encoding="utf-8") as f:
            toks = f.read().split()
        out_toks = engine.humanize_tokens(toks, temperature=args.temperature)
        dt = time.perf_counter() - t0
        print(f"Humanized {len(toks)} tokens in {dt*1000:.1f} ms")
        print(" ".join(out_toks[:128]))
    else:
        print("Provide -in_json <quantized.json> or -in_tokens <tokens.txt> to run inference.")


if __name__ == "__main__":
    main()
