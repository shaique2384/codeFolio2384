import argparse
import gc
import json
import math
import os
import time
import torch
import torch.nn as nn
from torch.nn import functional as F



## 1. HYPERPARAMETERS & CLI ARGUMENTS (RTX 3060 TI 8GB + 16GB RAM + 8M C / 2M BUF)
parser = argparse.ArgumentParser(
    description="Train Unquantizer GPT from Quantized Frame Features (train.json/val.json) -> Unquantized Labels"
)
parser.add_argument("-batch_size", type=int, default=64, help="Batch size for 8GB VRAM (default: 64)")
parser.add_argument("-block_size", type=int, default=128, help="Context window in frames/tokens (128 for 32nd legato)")
parser.add_argument("-max_iters", type=int, default=25000, help="Upper bound on training steps")
parser.add_argument("-max_hours", type=float, default=2.5, help="Wall-clock training budget in hours (default: 2.5)")
parser.add_argument("-eval_iters", type=int, default=100, help="Batches per train/val loss evaluation")
parser.add_argument("-eval_every", type=int, default=1000, help="Evaluate loss every N steps")
parser.add_argument("-save_every", type=int, default=2500, help="Save periodic checkpoint every N steps")
parser.add_argument("-log_every_mins", type=float, default=5.0, help="Print progress every N minutes")
parser.add_argument("-lr", type=float, default=3e-4, help="Peak AdamW learning rate")
parser.add_argument("-grad_clip", type=float, default=1.0, help="Gradient norm clip threshold (0 to disable)")
parser.add_argument("-cosine_lr", action="store_true", help="Use warmup + cosine LR decay over max_iters")
parser.add_argument("-n_embd", type=int, default=512, help="Embedding dimension (divisible by n_head)")
parser.add_argument("-n_layer", type=int, default=10, help="Number of Transformer decoder blocks")
parser.add_argument("-n_head", type=int, default=8, help="Number of attention heads")
parser.add_argument("-dropout", type=float, default=0.25, help="Dropout rate (default: 0.25)")
parser.add_argument("-no_amp", action="store_true", help="Disable CUDA mixed precision (AMP)")
parser.add_argument("-compile", action="store_true", help="Attempt torch.compile for extra kernel speed")
parser.add_argument("-train_q_json", type=str, default="train.json", help="Quantized train JSON (quantize=True)")
parser.add_argument("-val_q_json", type=str, default="val.json", help="Quantized val JSON (quantize=True)")
parser.add_argument(
    "-train_unq_json",
    type=str,
    default="unquantized_train.json",
    help="Unquantized train JSON labels (quantize=False)",
)
parser.add_argument(
    "-val_unq_json",
    type=str,
    default="unquantized_val.json",
    help="Unquantized val JSON labels (quantize=False)",
)
parser.add_argument("-ckpt", type=str, default="unquantizer_c_8m_2buf.pt", help="Model weights checkpoint path (.pt)")
args, _ = parser.parse_known_args()

assert args.n_embd % args.n_head == 0, "n_embd must be divisible by n_head"

# Musical & trading-phrase structure constants at 120 BPM (4/4 time)
BPM = 120.0
BEATS_PER_MEASURE = 4
SECONDS_PER_MEASURE = (60.0 / BPM) * BEATS_PER_MEASURE              # 2.0s per measure at 120 BPM
SOLO_MEASURES = 8
ANALYSIS_MEASURES = 6
BUFFER_MEASURES = 2                                                  # 4.0s compute buffer
PLAYBACK_MEASURES = 8
FULL_TRADE_CYCLE_MEASURES = SOLO_MEASURES + ANALYSIS_MEASURES + PLAYBACK_MEASURES  # 22m trade cycle
SOLO_QUARTERS = SOLO_MEASURES * BEATS_PER_MEASURE                    # 32 quarter notes = 16.0s
ANALYSIS_QUARTERS = ANALYSIS_MEASURES * BEATS_PER_MEASURE            # 24 quarter notes = 12.0s
BUFFER_QUARTERS = BUFFER_MEASURES * BEATS_PER_MEASURE                # 8 quarter notes = 4.0s
PLAYBACK_QUARTERS = PLAYBACK_MEASURES * BEATS_PER_MEASURE            # 32 quarter notes = 16.0s
TARGET_KEY = "C"

device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = args.batch_size
block_size = args.block_size
max_iters = args.max_iters
max_seconds = args.max_hours * 3600.0
learning_rate = args.lr
grad_clip = args.grad_clip
eval_iters = args.eval_iters
eval_every = args.eval_every
save_every = args.save_every
log_every_sec = max(10.0, args.log_every_mins * 60.0)
n_embd = args.n_embd
n_layer = args.n_layer
n_head = args.n_head
dropout = args.dropout
use_amp = (device == "cuda") and (not args.no_amp)

amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

if device == "cuda":
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

print(
    f"Device: {device} | Key: {TARGET_KEY} | Solo: {SOLO_MEASURES}m ({SOLO_QUARTERS}q) | "
    f"Analysis: {ANALYSIS_MEASURES}m ({ANALYSIS_QUARTERS}q) + Buffer: {BUFFER_MEASURES}m ({BUFFER_QUARTERS}q) | "
    f"Playback: {PLAYBACK_MEASURES}m ({PLAYBACK_QUARTERS}q) | AMP: {use_amp} ({amp_dtype}) | "
    f"batch_size: {batch_size} | block_size: {block_size} | model: {n_layer}L/{n_head}H/{n_embd}D | "
    f"dropout: {dropout} | cap: {args.max_hours:.2f}h | progress: every {args.log_every_mins:.1f}m"
)



## 2. STRUCTURED MELODY & MICRO-TIMING VOCABULARY
PITCH_TOKENS = [f"PITCH_{m}" for m in range(128)] + ["PITCH_SILENCE"]
VEL_TOKENS = [f"VEL_{v}" for v in range(0, 128, 4)]  # 32 velocity buckets (0..124)
# Micro-timing offset buckets (in grid subdivisions, -16 to +16 around quantized grid)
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
    """Map (raw_beat - q_beat) in beats to one of 33 buckets [-16..+16] grid steps."""
    step_beats = 1.0 / max(1, int(subdivisions))
    rel_steps = int(round((float(raw_beat or 0.0) - float(q_beat or 0.0)) / step_beats))
    clamped = max(-16, min(16, rel_steps)) + 16  # 0..32
    return f"OFF_{clamped}"


def _structural_marker_for_frame(i, q_beat, prev_measure_idx):
    """Returns a structural token for the frame if at an 8m/6m/2m/bar boundary, else None."""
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


def frames_to_feature_and_label_tokens(q_frames, unq_frames, subdivisions=8):
    """
    Aligns quantized frames (train.json / val.json) with unquantized frames
    (unquantized_train.json / unquantized_val.json) into parallel 1D token tensors
    with identical lengths and aligned musical positions.
    """
    n_pairs = min(len(q_frames), len(unq_frames))
    x_ids = []
    y_ids = []
    prev_measure_idx = -1

    for i in range(n_pairs):
        qf = q_frames[i]
        uf = unq_frames[i]

        q_beat = float(qf.get("beat_120bpm", 0.0))
        u_raw_beat = float(uf.get("raw_beat_120bpm", uf.get("beat_120bpm", q_beat)))
        measure_idx = int(max(0.0, q_beat) // BEATS_PER_MEASURE)

        marker = _structural_marker_for_frame(i, q_beat, prev_measure_idx)
        prev_measure_idx = measure_idx
        if marker is not None:
            m_id = token_to_id[marker]
            x_ids.append(m_id)
            y_ids.append(m_id)

        q_note = qf.get("midi_note")
        q_pitch_tok = f"PITCH_{int(q_note)}" if q_note is not None else "PITCH_SILENCE"
        q_vel_tok = _vel_bucket_token(qf.get("amp_128", 0))

        u_note = uf.get("midi_note")
        u_pitch_tok = f"PITCH_{int(u_note)}" if u_note is not None else "PITCH_SILENCE"
        u_vel_tok = _vel_bucket_token(uf.get("amp_128", 0))
        u_off_tok = _offset_bucket_token(q_beat, u_raw_beat, subdivisions=subdivisions)

        x_ids.extend([
            token_to_id.get(q_pitch_tok, token_to_id["<UNK>"]),
            token_to_id.get(q_vel_tok, token_to_id["<UNK>"]),
            token_to_id["<PAD>"],
        ])
        y_ids.extend([
            token_to_id.get(u_pitch_tok, token_to_id["<UNK>"]),
            token_to_id.get(u_vel_tok, token_to_id["<UNK>"]),
            token_to_id.get(u_off_tok, token_to_id["<UNK>"]),
        ])

    return torch.tensor(x_ids, dtype=torch.long), torch.tensor(y_ids, dtype=torch.long)


def load_paired_dataset(q_json_path, unq_json_path):
    if not os.path.exists(q_json_path):
        raise FileNotFoundError(f"Quantized feature JSON '{q_json_path}' not found.")
    if not os.path.exists(unq_json_path):
        raise FileNotFoundError(f"Unquantized label JSON '{unq_json_path}' not found.")

    with open(q_json_path, "r", encoding="utf-8") as fq:
        q_payload = json.load(fq)
    with open(unq_json_path, "r", encoding="utf-8") as fu:
        u_payload = json.load(fu)

    q_frames = q_payload["frames"] if isinstance(q_payload, dict) else q_payload
    u_frames = u_payload["frames"] if isinstance(u_payload, dict) else u_payload
    subdiv = (q_payload.get("quantize_subdivisions") if isinstance(q_payload, dict) else None) or 8

    x_tensor, y_tensor = frames_to_feature_and_label_tokens(q_frames, u_frames, subdivisions=subdiv)
    del q_payload, u_payload
    gc.collect()

    if len(x_tensor) <= block_size:
        raise ValueError(
            f"Paired sequence length ({len(x_tensor)}) from '{q_json_path}' & '{unq_json_path}' "
            f"is too short for block_size={block_size}."
        )
    return x_tensor, y_tensor


print("Loading quantized features & unquantized human performance labels...")
t_load = time.perf_counter()
train_X, train_Y = load_paired_dataset(args.train_q_json, args.train_unq_json)
val_X, val_Y = load_paired_dataset(args.val_q_json, args.val_unq_json)
print(
    f"Loaded in {time.perf_counter() - t_load:.2f}s | "
    f"train tokens: {len(train_X):,} | val tokens: {len(val_X):,}"
)



## 3. PAIRED BATCH SAMPLER (QUANTIZED FEATURES X -> UNQUANTIZED LABELS Y)
def get_batch(split):
    """Samples aligned (B, T) quantized feature inputs X and (B, T) unquantized label targets Y."""
    src_x, src_y = (train_X, train_Y) if split == "train" else (val_X, val_Y)
    max_start = len(src_x) - block_size
    ix = torch.randint(0, max_start, (batch_size,))
    xb = torch.stack([src_x[i : i + block_size] for i in ix])
    yb = torch.stack([src_y[i : i + block_size] for i in ix])
    return xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)


def get_lr(step_idx):
    """Optional warmup + cosine decay schedule."""
    if not args.cosine_lr:
        return learning_rate
    warmup_steps = min(250, max(1, max_iters // 20))
    min_lr = learning_rate * 0.1
    if step_idx < warmup_steps:
        return learning_rate * float(step_idx + 1) / float(warmup_steps)
    if step_idx >= max_iters:
        return min_lr
    decay_ratio = float(step_idx - warmup_steps) / float(max(1, max_iters - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)



## 4. LOSS ESTIMATION
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out



## 5. GPT ARCHITECTURE (SAME PRE-NORM DECODER AS MELODY GENERATOR)
class Head(nn.Module):
    """Single causal self-attention head."""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    """Multiple causal self-attention heads in parallel."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Position-wise MLP block."""

    def __init__(self, emb_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-Norm Transformer decoder block."""

    def __init__(self, emb_dim, num_heads):
        super().__init__()
        head_size = emb_dim // num_heads
        self.ln1 = nn.LayerNorm(emb_dim)
        self.sa = MultiHeadAttention(num_heads, head_size)
        self.ln2 = nn.LayerNorm(emb_dim)
        self.ffwd = FeedForward(emb_dim)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_sz):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_sz, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, num_heads=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_sz)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(self, index, targets=None):
        B, T = index.shape
        if T > block_size:
            raise ValueError(f"Sequence length T={T} exceeds block_size={block_size}.")

        tok_embd = self.token_embedding_table(index)
        pos_embd = self.position_embedding_table(torch.arange(T, device=index.device))
        x = tok_embd + pos_embd
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss

    @torch.no_grad()
    def humanize_sequence(self, q_seq_ids, temperature=0.8):
        """Maps a quantized token sequence (1, T) to unquantized label token IDs."""
        self.eval()
        idx_cond = q_seq_ids[:, -block_size:]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits, _ = self(idx_cond)
        scaled = logits.float() / max(temperature, 1e-6)
        probs = F.softmax(scaled, dim=-1)
        sampled = torch.multinomial(probs.view(-1, vocab_size), num_samples=1)
        return sampled.view(q_seq_ids.shape[0], -1)


def save_checkpoint(path, model_obj, step_idx, elapsed_sec):
    ckpt_dir = os.path.dirname(path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
    raw_model = getattr(model_obj, "_orig_mod", model_obj)
    cpu_state = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
    torch.save(
        {
            "model_state_dict": cpu_state,
            "step": step_idx,
            "elapsed_sec": elapsed_sec,
            "bpm": BPM,
            "key": TARGET_KEY,
            "solo_measures": SOLO_MEASURES,
            "analysis_measures": ANALYSIS_MEASURES,
            "buffer_measures": BUFFER_MEASURES,
            "playback_measures": PLAYBACK_MEASURES,
            "solo_quarters": SOLO_QUARTERS,
            "analysis_quarters": ANALYSIS_QUARTERS,
            "buffer_quarters": BUFFER_QUARTERS,
            "playback_quarters": PLAYBACK_QUARTERS,
            "block_size": block_size,
            "n_embd": n_embd,
            "n_layer": n_layer,
            "n_head": n_head,
            "vocab_size": vocab_size,
        },
        path,
    )



## 6. INITIALIZE MODEL & OPTIONAL CHECKPOINT RESUME
model = GPTLanguageModel(vocab_size).to(device)
num_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Unquantizer GPT parameters: {num_params:.2f}M")

start_step = 0
prior_elapsed = 0.0

if os.path.exists(args.ckpt):
    print(f"Loading model weights from '{args.ckpt}'...")
    ckpt_data = torch.load(args.ckpt, map_location=device)
    if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data:
        model.load_state_dict(ckpt_data["model_state_dict"])
        start_step = int(ckpt_data.get("step", 0))
        prior_elapsed = float(ckpt_data.get("elapsed_sec", 0.0))
    else:
        model.load_state_dict(ckpt_data)
    print(f"Loaded weights successfully (start_step={start_step}, prior_elapsed={prior_elapsed:.1f}s).")
else:
    print("No existing checkpoint found; starting fresh training.")

if args.compile and hasattr(torch, "compile"):
    try:
        model = torch.compile(model)
        print("torch.compile enabled.")
    except Exception as exc:
        print(f"torch.compile skipped ({exc}); using eager mode.")



## 7. TRAINING LOOP WITH TIME CAP, PROGRESS LOGS & PERIODIC CHECKPOINTS
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
t0 = time.monotonic()
last_log_t = t0
last_log_step = start_step
step = start_step
last_loss_val = None

try:
    for step in range(start_step, max_iters):
        elapsed = time.monotonic() - t0
        if elapsed >= max_seconds:
            print(f"Reached {args.max_hours:.2f}h time cap at step {step} ({elapsed/3600:.2f}h).")
            break

        cur_lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = cur_lr

        if step % eval_every == 0:
            losses = estimate_loss()
            print(
                f"step: {step} | elapsed: {elapsed/60:.1f}m | lr: {cur_lr:.2e} | "
                f"train loss: {losses['train']:.3f} | val loss: {losses['val']:.3f}"
            )

        xb, yb = get_batch("train")
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _, loss = model(xb, yb)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        last_loss_val = float(loss.item())
        now_t = time.monotonic()
        if (now_t - last_log_t) >= log_every_sec:
            dt_log = max(1e-6, now_t - last_log_t)
            steps_since_log = (step + 1) - last_log_step
            rem_min = max(0.0, (max_seconds - elapsed) / 60.0)
            est_steps_rem = int(rem_min * 60.0 * (steps_since_log / dt_log))
            print(
                f"[progress {args.log_every_mins:.0f}m] step: {step + 1}/{max_iters} "
                f"(+{(step + 1) - start_step} session) | elapsed: {elapsed/60:.1f}m "
                f"| rem budget: {rem_min:.1f}m (~{est_steps_rem} steps) | "
                f"speed: {steps_since_log / dt_log:.2f} step/s | loss: {last_loss_val:.3f}"
            )
            last_log_t = now_t
            last_log_step = step + 1

        if save_every > 0 and step > start_step and (step % save_every == 0):
            save_checkpoint(args.ckpt, model, step + 1, prior_elapsed + elapsed)
            print(f"Periodic checkpoint saved -> {args.ckpt} (step {step + 1})")

finally:
    total_session_sec = time.monotonic() - t0
    save_checkpoint(args.ckpt, model, step + 1, prior_elapsed + total_session_sec)
    print(f"Final checkpoint saved -> {args.ckpt} (step {step + 1}, session {total_session_sec/60:.1f}m)")



## 8. SAMPLE UNQUANTIZED HUMANIZED TOKENS FROM VAL WINDOW
raw_gen_model = getattr(model, "_orig_mod", model)
sample_q = val_X[:block_size].unsqueeze(0).to(device)
pred_ids = raw_gen_model.humanize_sequence(sample_q, temperature=0.8)[0].tolist()
print("Sample quantized input :", " ".join(decode_tokens(sample_q[0, :32].tolist())))
print("Sample unquantized out :", " ".join(decode_tokens(pred_ids[:32])))