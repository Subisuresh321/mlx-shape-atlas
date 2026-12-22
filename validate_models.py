import csv
import os
import statistics
import time
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


class KVCache:
    def __init__(self, n_kv, head_dim, max_len, dtype=mx.float16):
        self.k = mx.zeros((1, n_kv, max_len, head_dim), dtype=dtype)
        self.v = mx.zeros((1, n_kv, max_len, head_dim), dtype=dtype)
        self.offset = 0

    def update(self, k_new, v_new):
        t = k_new.shape[2]
        start = self.offset
        self.k[:, :, start : start + t, :] = k_new
        self.v[:, :, start : start + t, :] = v_new
        self.offset += t
        return self.k[:, :, : self.offset, :], self.v[:, :, : self.offset, :]


class DecoderLayer(nn.Module):
    def __init__(self, hidden, inter, n_q, n_kv, head_dim):
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.norm1 = nn.RMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, n_q * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q * head_dim, hidden, bias=False)
        self.rope = nn.RoPE(head_dim)

        self.norm2 = nn.RMSNorm(hidden)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def __call__(self, x, cache=None):
        B, T, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(B, T, self.n_q, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, T, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, T, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is not None:
            k, v = cache.update(k, v)

        mask = "causal" if T > 1 else None
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, self.n_q * self.head_dim)
        x = x + self.o_proj(attn)

        h2 = self.norm2(x)
        x = x + self.down_proj(nn.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class TinyDecoder(nn.Module):
    def __init__(self, vocab, hidden, inter, layers, n_q, n_kv, head_dim):
        super().__init__()
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = [DecoderLayer(hidden, inter, n_q, n_kv, head_dim) for _ in range(layers)]
        self.norm = nn.RMSNorm(hidden)

    def __call__(self, tokens, caches=None):
        x = self.embed(tokens)
        for i, layer in enumerate(self.layers):
            x = layer(x, caches[i] if caches is not None else None)
        x = self.norm(x)
        return self.embed.as_linear(x)


def count_params(model):
    return sum(v.size for _, v in tree_flatten(model.parameters()))


def bench_runs(fn, n=7, warmup=2):
    for _ in range(warmup):
        fn()
    mx.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    med = statistics.median(ts)
    q1, _, q3 = statistics.quantiles(ts, n=4, method="inclusive")
    return med, q3 - q1


def eval_model(name, cfg, quantize_4bit=False):
    model = TinyDecoder(**cfg)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    n_params = count_params(model)

    if quantize_4bit:
        nn.quantize(model, group_size=64, bits=4)
        mx.eval(model.parameters())

    # Reset after quantization so peak_gb measures inference, not transient fp16 build
    mx.clear_cache()
    mx.reset_peak_memory()

    precision = "4bit_gs64" if quantize_4bit else "fp16"
    prefill_len = 512
    decode_steps = 32
    prompt = mx.random.randint(0, cfg["vocab"], (1, prefill_len))
    mx.eval(prompt)

    def run_prefill():
        caches = [KVCache(cfg["n_kv"], cfg["head_dim"], prefill_len + 64) for _ in range(cfg["layers"])]
        logits = model(prompt, caches)
        mx.eval(logits)

    pf_med, pf_iqr = bench_runs(run_prefill, n=7, warmup=2)
    pf_tok_s = prefill_len / pf_med

    # Prepare a fixed 512-token cache for decode timing
    base_caches = [KVCache(cfg["n_kv"], cfg["head_dim"], prefill_len + decode_steps + 32) for _ in range(cfg["layers"])]
    mx.eval(model(prompt, base_caches))
    tok1 = mx.array([[42]])
    mx.eval(tok1)

    def run_decode_m1():
        for c in base_caches:
            c.offset = prefill_len
        t = tok1
        for _ in range(decode_steps):
            logits = model(t, base_caches)
            t = mx.argmax(logits[:, -1:, :], axis=-1)
            mx.eval(t)

    dec_med, dec_iqr = bench_runs(run_decode_m1, n=7, warmup=2)
    dec_tok_s = decode_steps / dec_med
    peak_gb = mx.get_peak_memory() / 1e9

    row = {
        "model": name,
        "precision": precision,
        "params_M": round(n_params / 1e6, 2),
        "prefill_512_ms": round(pf_med * 1e3, 2),
        "prefill_iqr_ms": round(pf_iqr * 1e3, 2),
        "prefill_tok_s": round(pf_tok_s, 1),
        "decode_m1_tok_s": round(dec_tok_s, 1),
        "decode_m1_iqr_ms": round(dec_iqr * 1e3 / decode_steps, 3),
        "peak_gb": round(peak_gb, 3),
    }

    # For 4-bit good model, also test full-model speculative/batch M=1,8,9,16 decode step
    batch_rows = []
    if quantize_4bit and name == "A_m3_good":
        for M in [1, 4, 8, 9, 16, 17, 32, 33]:
            toks = mx.random.randint(0, cfg["vocab"], (1, M))
            mx.eval(toks)

            def run_step():
                for c in base_caches:
                    c.offset = prefill_len
                logits = model(toks, base_caches)
                mx.eval(logits)

            step_med, step_iqr = bench_runs(run_step, n=11, warmup=3)
            batch_rows.append(
                {
                    "model": name,
                    "precision": precision,
                    "M": M,
                    "step_ms": round(step_med * 1e3, 3),
                    "iqr_ms": round(step_iqr * 1e3, 3),
                    "ms_per_tok": round(step_med * 1e3 / M, 3),
                    "tok_s": round(M / step_med, 1),
                }
            )

    del model, base_caches, prompt, tok1
    mx.clear_cache()
    return row, batch_rows


def main():
    configs = [
        ("A_m3_good", dict(vocab=32000, hidden=1024, inter=3584, layers=34, n_q=16, n_kv=4, head_dim=64)),
        ("B_bad_headdim256", dict(vocab=32000, hidden=1024, inter=3584, layers=34, n_q=4, n_kv=1, head_dim=256)),
        ("C_bad_unaligned", dict(vocab=50257, hidden=1032, inter=3592, layers=32, n_q=12, n_kv=4, head_dim=80)),
    ]

    rows = []
    batch_rows = []

    print("=== 1. END-TO-END ~0.5B DECODER VALIDATION (fp16) ===")
    print(f"{'Model':<18} | {'Params':>7} | {'Prefill 512':>13} | {'Decode M=1':>11} | {'Peak RAM':>8}")
    print("-" * 70)
    for name, cfg in configs:
        r, _ = eval_model(name, cfg, quantize_4bit=False)
        rows.append(r)
        print(
            f"{r['model']:<18} | {r['params_M']:5.1f}M | "
            f"{r['prefill_tok_s']:7.1f} tok/s | {r['decode_m1_tok_s']:6.1f} tok/s | {r['peak_gb']:6.3f} GB"
        )
        time.sleep(5)

    print("\n=== 2. END-TO-END ~0.5B DECODER VALIDATION (4-bit, gs=64) ===")
    print(f"{'Model':<18} | {'Params':>7} | {'Prefill 512':>13} | {'Decode M=1':>11} | {'Peak RAM':>8}")
    print("-" * 70)
    for name, cfg in configs[:2]:  # C_bad_unaligned (H=1032) is invalid for gs=64
        r, b_rows = eval_model(name, cfg, quantize_4bit=True)
        rows.append(r)
        batch_rows.extend(b_rows)
        print(
            f"{r['model']:<18} | {r['params_M']:5.1f}M | "
            f"{r['prefill_tok_s']:7.1f} tok/s | {r['decode_m1_tok_s']:6.1f} tok/s | {r['peak_gb']:6.3f} GB"
        )
        time.sleep(5)

    print("\n=== 3. FULL-MODEL 4-BIT SPECULATIVE / BATCH STEP CLIFF (A_m3_good, KV=512) ===")
    print(f"{'M':>4} | {'Step (ms)':>10} | {'IQR (ms)':>9} | {'ms/tok':>8} | {'Throughput':>12}")
    print("-" * 54)
    for br in batch_rows:
        print(
            f"{br['M']:4d} | {br['step_ms']:10.3f} | {br['iqr_ms']:9.3f} | "
            f"{br['ms_per_tok']:8.3f} | {br['tok_s']:7.1f} tok/s"
        )

    os.makedirs("atlas", exist_ok=True)
    with open("atlas/e2e_validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if batch_rows:
        with open("atlas/e2e_batch_cliff.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(batch_rows[0].keys()))
            w.writeheader()
            w.writerows(batch_rows)

    print("\nSaved atlas/e2e_validation.csv and atlas/e2e_batch_cliff.csv")


if __name__ == "__main__":
    main()
