import argparse
import json
import mmap
import os
import random
import time
import torch
import torch.nn as nn
from torch.nn import functional as F


## 1. HYPERPARAMETERS & CLI ARGUMENTS (RTX 3060 TI 8GB + 16GB RAM + 16M CYCLE)
parser = argparse.ArgumentParser(
    description="Melody Transformer for 16m Cycle (8m Solo / 6m Analysis / 2m Buffer / 8m Playback) in Key of C"
)
parser.add_argument("-batch_size", type=int, default=256, help="Batch size (e.g., 128 or 256 with AMP on 8GB VRAM)")
parser.add_argument("-block_size", type=int, default=128, help="Context window in tokens (128 for 32nd legato)")
parser.add_argument("-max_iters", type=int, default=25000, help="Upper bound on training steps")
parser.add_argument("-max_hours", type=float, default=4.0, help="Wall-clock training budget in hours (default: 4.0)")
parser.add_argument("-eval_iters", type=int, default=200, help="Batches per train/val loss evaluation")
parser.add_argument("-eval_every", type=int, default=1000, help="Evaluate loss every N steps")
parser.add_argument("-log_every_mins", type=float, default=5.0, help="Print wall-clock progress every N minutes")
parser.add_argument("-save_every", type=int, default=2500, help="Save periodic checkpoint every N steps")
parser.add_argument("-lr", type=float, default=3e-4, help="Peak AdamW learning rate")
parser.add_argument("-grad_clip", type=float, default=1.0, help="Gradient norm clip threshold (0 to disable)")
parser.add_argument("-n_embd", type=int, default=512, help="Embedding dimension (divisible by n_head)")
parser.add_argument("-n_layer", type=int, default=10, help="Number of Transformer decoder blocks")
parser.add_argument("-n_head", type=int, default=8, help="Number of attention heads")
parser.add_argument("-dropout", type=float, default=0.15, help="Dropout rate")
parser.add_argument("-no_amp", action="store_true", help="Disable CUDA mixed precision (AMP)")
parser.add_argument("-compile", action="store_true", help="Attempt torch.compile for extra kernel speed")
parser.add_argument("-train_tokens", type=str, default="train_tokens.txt", help="Training token stream or JSON file")
parser.add_argument("-val_tokens", type=str, default="val_tokens.txt", help="Validation token stream or JSON file")
parser.add_argument("-ckpt", type=str, default="solo_bot_c_8m_2buf.pt", help="Model weights checkpoint path (.pt)")
args, _ = parser.parse_known_args()

assert args.n_embd % args.n_head == 0, "n_embd must be divisible by n_head"

# Musical & 16-measure trading-phrase constants at 120 BPM (4/4 time)
BPM = 120.0
BEATS_PER_MEASURE = 4
SECONDS_PER_MEASURE = (60.0 / BPM) * BEATS_PER_MEASURE    # 2.0s per measure at 120 BPM
SOLO_MEASURES = 8
ANALYSIS_MEASURES = 6
BUFFER_MEASURES = 2                                        # 4.0s compute buffer
PLAYBACK_MEASURES = 8
FULL_TRADE_CYCLE_MEASURES = SOLO_MEASURES + PLAYBACK_MEASURES  # 16m full human/AI trade cycle
SOLO_QUARTERS = SOLO_MEASURES * BEATS_PER_MEASURE          # 32 quarter notes = 16.0s
ANALYSIS_QUARTERS = ANALYSIS_MEASURES * BEATS_PER_MEASURE  # 24 quarter notes = 12.0s
BUFFER_QUARTERS = BUFFER_MEASURES * BEATS_PER_MEASURE      # 8 quarter notes = 4.0s
PLAYBACK_QUARTERS = PLAYBACK_MEASURES * BEATS_PER_MEASURE  # 32 quarter notes = 16.0s
TARGET_KEY = "C"

device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = args.batch_size
block_size = args.block_size
max_iters = args.max_iters
max_seconds = args.max_hours * 3600.0
log_every_seconds = max(args.log_every_mins * 60.0, 1.0)
learning_rate = args.lr
grad_clip = args.grad_clip
eval_iters = args.eval_iters
eval_every = args.eval_every
save_every = args.save_every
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
    f"Device: {device} | Key: {TARGET_KEY} | Cycle: {FULL_TRADE_CYCLE_MEASURES}m | "
    f"Solo: {SOLO_MEASURES}m ({SOLO_QUARTERS}q) | Analysis: {ANALYSIS_MEASURES}m ({ANALYSIS_QUARTERS}q) + "
    f"Buffer: {BUFFER_MEASURES}m ({BUFFER_QUARTERS}q) | Playback: {PLAYBACK_MEASURES}m ({PLAYBACK_QUARTERS}q) | "
    f"AMP: {use_amp} ({amp_dtype}) | batch_size: {batch_size} | block_size: {block_size} | "
    f"model: {n_layer}L/{n_head}H/{n_embd}D | cap: {args.max_hours:.2f}h | progress: every {args.log_every_mins:.1f}m",
    flush=True,
)



## 2. STRUCTURED MELODY TOKEN VOCABULARY (KEY OF C + 16M TRADING CYCLE)
PITCH_TOKENS = [f"PITCH_{m}" for m in range(128)]
REST_TOKENS = [f"REST_{d}" for d in range(1, 33)]     # grid steps up to 1 full bar of 32nds
DUR_TOKENS = [f"DUR_{d}" for d in range(1, 33)]       # note durations in grid steps
VEL_TOKENS = [f"VEL_{v}" for v in range(0, 128, 4)]   # 32 velocity buckets (0..124)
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


def frames_to_token_list(frames):
    """Converts a list of frame dicts (from train.json / val.json) into structured vocabulary tokens."""
    toks = ["KEY_C"]
    prev_measure = None
    prev_phase = None
    in_bar = False

    for fr in frames:
        m_idx = fr.get("measure_idx")
        phase = fr.get("trade_phase")

        if m_idx != prev_measure:
            if in_bar:
                toks.append("BAR_END")
                in_bar = False

            if phase != prev_phase:
                if prev_phase == "HUMAN_SOLO_8M_COMPUTE_2M":
                    toks.extend(["BUF_2M_END", "SOLO_8M_END"])
                elif prev_phase == "MODEL_PLAYBACK_8M":
                    toks.append("PLAYBACK_8M_END")

                if phase == "HUMAN_SOLO_8M_ANALYZE_6M":
                    toks.extend(["SOLO_8M_START", "ANALYSIS_6M_START"])
                elif phase == "HUMAN_SOLO_8M_COMPUTE_2M":
                    toks.extend(["ANALYSIS_6M_END", "BUF_2M_START"])
                elif phase == "MODEL_PLAYBACK_8M":
                    toks.append("PLAYBACK_8M_START")

            if m_idx is not None:
                toks.append("BAR_START")
                in_bar = True

        prev_measure = m_idx
        prev_phase = phase

        midi_note = fr.get("midi_note")
        amp_128 = int(fr.get("amp_128", 0) or 0)
        if midi_note is not None and amp_128 > 0:
            vel_bucket = min(124, max(0, (amp_128 // 4) * 4))
            toks.extend([f"PITCH_{int(midi_note)}", f"VEL_{vel_bucket}"])
        else:
            toks.append("REST_1")

    if in_bar:
        toks.append("BAR_END")
    return toks


def load_token_stream(filename):
    """Loads a JSON frame stream if applicable; returns None for plain token text files."""
    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Token file '{filename}' not found. Provide a space-separated token file or frame JSON."
        )

    if filename.endswith(".json"):
        with open(filename, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and isinstance(payload.get("frames"), list):
            tok_list = frames_to_token_list(payload["frames"])
            return torch.tensor(encode_tokens(tok_list), dtype=torch.long)

    return None


_cached_streams = {}


def get_cached_stream(split):
    filename = args.train_tokens if split == "train" else args.val_tokens
    if filename in _cached_streams:
        return _cached_streams[filename]
    stream = load_token_stream(filename)
    _cached_streams[filename] = stream
    return stream



## 3. MEMORY-MAPPED BATCH SAMPLER (CAPPED TO PROTECT 16GB SYSTEM RAM)
def get_random_chunk(split):
    """Reads a random contiguous token slice from train or val using mmap or JSON stream."""
    cached = get_cached_stream(split)
    if cached is not None:
        max_tok_window = max(block_size * batch_size, block_size + 64)
        if len(cached) <= max_tok_window:
            return cached
        start_idx = random.randint(0, len(cached) - max_tok_window - 1)
        return cached[start_idx : start_idx + max_tok_window]

    filename = args.train_tokens if split == "train" else args.val_tokens
    chunk_bytes = min(max(block_size * batch_size * 12, 131072), 8 * 1024 * 1024)
    with open(filename, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            file_size = len(mm)
            if file_size <= chunk_bytes + 1:
                mm.seek(0)
                raw = mm.read()
            else:
                start_pos = random.randint(0, file_size - chunk_bytes - 1)
                mm.seek(start_pos)
                raw = mm.read(chunk_bytes)

    text = raw.decode("utf-8", errors="ignore").replace("\r", " ").replace("\n", " ")
    tok_list = text.split()
    if len(tok_list) <= block_size + 1:
        raise ValueError(f"Chunk from '{filename}' had too few tokens ({len(tok_list)}) for block_size={block_size}.")

    return torch.tensor(encode_tokens(tok_list), dtype=torch.long)


def get_batch(split):
    """Samples (B, T) input token sequences and shifted (B, T) next-token targets."""
    data = get_random_chunk(split)
    max_start = len(data) - block_size - 1
    ix = torch.randint(0, max_start, (batch_size,))
    inputs = torch.stack([data[i : i + block_size] for i in ix])
    targets = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)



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



## 5. GPT ARCHITECTURE (PRE-NORM DECODER)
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
    def generate(self, index, max_new_tokens, temperature=1.0):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = index[:, -block_size:]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :].float() / max(temperature, 1e-6)
            probs = F.softmax(next_logits, dim=-1)
            index_next = torch.multinomial(probs, num_samples=1)
            index = torch.cat((index, index_next), dim=1)
        return index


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
            "full_trade_cycle_measures": FULL_TRADE_CYCLE_MEASURES,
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
print(f"Model parameters: {num_params:.2f}M", flush=True)

start_step = 0
prior_elapsed = 0.0

if os.path.exists(args.ckpt):
    print(f"Loading model weights from '{args.ckpt}'...", flush=True)
    ckpt_data = torch.load(args.ckpt, map_location=device)
    if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data:
        model.load_state_dict(ckpt_data["model_state_dict"])
        start_step = int(ckpt_data.get("step", 0))
        prior_elapsed = float(ckpt_data.get("elapsed_sec", 0.0))
    else:
        model.load_state_dict(ckpt_data)
    print(f"Loaded weights successfully (start_step={start_step}, prior_elapsed={prior_elapsed:.1f}s).", flush=True)
else:
    print("No existing checkpoint found; starting fresh training.", flush=True)

if args.compile and hasattr(torch, "compile"):
    try:
        model = torch.compile(model)
        print("torch.compile enabled.", flush=True)
    except Exception as exc:
        print(f"torch.compile skipped ({exc}); using eager mode.", flush=True)



## 7. TRAINING LOOP WITH TIME CAP, PERIODIC LOGS & CHECKPOINTS
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
t0 = time.monotonic()
last_progress_time = t0
last_progress_step = start_step
step = start_step - 1
last_saved_step = start_step

try:
    for step in range(start_step, max_iters):
        now = time.monotonic()
        elapsed = now - t0
        if elapsed >= max_seconds:
            print(f"Reached {args.max_hours:.2f}h time cap at step {step} ({elapsed/3600:.2f}h).", flush=True)
            break

        if step % eval_every == 0:
            losses = estimate_loss()
            print(
                f"step: {step} | elapsed: {elapsed/60:.1f}m | "
                f"train loss: {losses['train']:.3f} | val loss: {losses['val']:.3f}",
                flush=True,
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

        after_step_now = time.monotonic()
        elapsed_after = after_step_now - t0
        if (after_step_now - last_progress_time) >= log_every_seconds:
            steps_done_this_session = (step + 1) - start_step
            steps_since_last_log = (step + 1) - last_progress_step
            dt_since_last_log = max(after_step_now - last_progress_time, 1e-6)
            speed_sps = steps_since_last_log / dt_since_last_log
            rem_mins = max((max_seconds - elapsed_after) / 60.0, 0.0)
            est_rem_steps = int(speed_sps * max(max_seconds - elapsed_after, 0.0))
            print(
                f"[progress {args.log_every_mins:.0f}m] step: {step + 1}/{max_iters} "
                f"(+{steps_done_this_session} session) | elapsed: {elapsed_after/60:.1f}m | "
                f"rem budget: {rem_mins:.1f}m (~{est_rem_steps} steps) | "
                f"speed: {speed_sps:.2f} step/s | loss: {loss.item():.3f}",
                flush=True,
            )
            last_progress_time = after_step_now
            last_progress_step = step + 1

        next_step = step + 1
        if save_every > 0 and next_step > start_step and (next_step % save_every == 0):
            save_checkpoint(args.ckpt, model, next_step, prior_elapsed + elapsed_after)
            last_saved_step = next_step
            print(f"Periodic checkpoint saved -> {args.ckpt} (step {next_step})", flush=True)

finally:
    total_session_sec = time.monotonic() - t0
    final_step = max(start_step, step + 1)
    if final_step > last_saved_step:
        save_checkpoint(args.ckpt, model, final_step, prior_elapsed + total_session_sec)
        print(f"Final checkpoint saved -> {args.ckpt} (step {final_step})", flush=True)
    print(
        f"Training session finished at step {final_step} in {total_session_sec/60:.1f}m "
        f"(total logged time: {(prior_elapsed + total_session_sec)/60:.1f}m).",
        flush=True,
    )



## 8. SAMPLE MELODY TOKENS (SEEDED WITH KEY_C + SOLO_8M_START)
raw_gen_model = getattr(model, "_orig_mod", model)
seed_ids = encode_tokens(["KEY_C", "SOLO_8M_START", "BAR_START"])
context = torch.tensor([seed_ids], dtype=torch.long, device=device)
generated_ids = raw_gen_model.generate(context, max_new_tokens=256, temperature=0.9)[0].tolist()
generated_tokens = decode_tokens(generated_ids)
print("Generated tokens:", " ".join(generated_tokens), flush=True)