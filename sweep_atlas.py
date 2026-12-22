import argparse
import csv
import datetime
import json
import os
import platform
import statistics
import subprocess
import time
import mlx.core as mx


ATLAS_DIR = "atlas"
N_REPEATS = 20
N_WARMUP = 3
POOL_TARGET_BYTES = 40 * 1024 * 1024  # 40 MB pool flushes L2/SLC cache for small M


def run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def save_env_metadata():
    os.makedirs(ATLAS_DIR, exist_ok=True)
    gpu_info = run_cmd(["system_profiler", "SPDisplaysDataType"])
    gpu_cores = "unknown"
    for line in gpu_info.splitlines():
        if "Total Number of Cores" in line:
            gpu_cores = line.split(":")[-1].strip()
            break

    meta = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "macos_version": run_cmd(["sw_vers", "-productVersion"]),
        "macos_build": run_cmd(["sw_vers", "-buildVersion"]),
        "python_version": platform.python_version(),
        "mlx_version": mx.__version__,
        "gpu_cores": gpu_cores,
        "power_source": run_cmd(["pmset", "-g", "batt"]).splitlines()[0]
        if run_cmd(["pmset", "-g", "batt"])
        else "unknown",
        "device_info": mx.device_info(),
        "n_warmup": N_WARMUP,
        "n_repeats": N_REPEATS,
        "pool_target_mb": POOL_TARGET_BYTES // (1024 * 1024),
    }
    path = os.path.join(ATLAS_DIR, "env.json")
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[env] Saved metadata -> {path}")
    print(
        f"[env] MLX {meta['mlx_version']} | {meta['device_info'].get('device_name')} "
        f"({gpu_cores} GPU cores) | macOS {meta['macos_version']} | {meta['power_source']}\n"
    )


def bench(fn, n=N_REPEATS, warmup=N_WARMUP):
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()

    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append(time.perf_counter() - t0)

    med = statistics.median(ts)
    q1, _, q3 = statistics.quantiles(ts, n=4, method="inclusive")
    return med, q3 - q1


def write_csv(filename, fieldnames, rows):
    os.makedirs(ATLAS_DIR, exist_ok=True)
    path = os.path.join(ATLAS_DIR, filename)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[saved] {len(rows)} rows -> {path}")


def make_qpool(N, K, bits, gs, dtype=mx.float16, max_pool=24):
    w0 = mx.random.normal((N, K)).astype(dtype)
    wq0, s0, b0 = mx.quantize(w0, group_size=gs, bits=bits)
    mx.eval(wq0, s0, b0)
    del w0
    nbytes = wq0.nbytes + s0.nbytes + b0.nbytes

    if nbytes >= POOL_TARGET_BYTES:
        pool_size = 1
    else:
        pool_size = max(1, min(max_pool, (POOL_TARGET_BYTES + nbytes - 1) // nbytes))

    pool = [(wq0, s0, b0)]
    for _ in range(pool_size - 1):
        w = mx.random.normal((N, K)).astype(dtype)
        wq, s, b = mx.quantize(w, group_size=gs, bits=bits)
        mx.eval(wq, s, b)
        del w
        pool.append((wq, s, b))
    return pool, nbytes


def make_dense_pool(K, N, dtype=mx.float16, flush_cache=True, max_pool=16):
    b0 = mx.random.normal((K, N)).astype(dtype)
    mx.eval(b0)
    nbytes = b0.nbytes

    if not flush_cache or nbytes >= POOL_TARGET_BYTES:
        return [b0], nbytes

    pool_size = max(1, min(max_pool, (POOL_TARGET_BYTES + nbytes - 1) // nbytes))
    pool = [b0]
    for _ in range(pool_size - 1):
        b = mx.random.normal((K, N)).astype(dtype)
        mx.eval(b)
        pool.append(b)
    return pool, nbytes


def time_qmm_once(M, K, N, bits, gs, dtype=mx.float16, pool_cache=None):
    if pool_cache is not None:
        pool, nbytes = pool_cache
    else:
        pool, nbytes = make_qpool(N, K, bits, gs, dtype=dtype)

    sub_pool = pool if M <= 65 else pool[: min(2, len(pool))]
    x = mx.random.normal((M, K)).astype(dtype)
    mx.eval(x)

    def run():
        return [
            mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=gs, bits=bits)
            for (wq, s, b) in sub_pool
        ]

    med_b, iqr_b = bench(run)
    med = med_b / len(sub_pool)
    iqr = iqr_b / len(sub_pool)
    gbps = nbytes / med / 1e9
    gflops = (2.0 * M * K * N) / med / 1e9

    del x
    if pool_cache is None:
        del pool
        mx.clear_cache()

    return med, iqr, nbytes, gbps, gflops


def time_dense_once(M, K, N, dtype=mx.float16):
    flush = M <= 65
    pool, nbytes = make_dense_pool(K, N, dtype=dtype, flush_cache=flush)
    a = mx.random.normal((M, K)).astype(dtype)
    mx.eval(a)

    inner = len(pool) if flush else (4 if M <= 64 else 2)
    if flush:
        def run():
            return [mx.matmul(a, b) for b in pool]
    else:
        b0 = pool[0]
        def run():
            return [mx.matmul(a, b0) for _ in range(inner)]

    med_b, iqr_b = bench(run)
    med = med_b / inner
    iqr = iqr_b / inner
    gbps = nbytes / med / 1e9
    gflops = (2.0 * M * K * N) / med / 1e9

    del a, pool
    mx.clear_cache()
    return med, iqr, nbytes, gbps, gflops


# ---------------------------------------------------------------------------
# PART 1: Fine-grained M switchover sweep (1..65 + 80..2048)
# ---------------------------------------------------------------------------
def run_m_switch(cooldown):
    print("=== PART: m_switch (Batch-size kernel switchover map) ===")
    K, N = 2048, 6144
    m_values = list(range(1, 66)) + [80, 96, 128, 192, 256, 384, 512, 1024, 2048]
    rows = []

    configs = [
        ("q4_gs64_fp16", "quant", 4, 64, mx.float16),
        ("q8_gs64_fp16", "quant", 8, 64, mx.float16),
        ("dense_fp16", "dense", 16, 0, mx.float16),
        ("dense_bf16", "dense", 16, 0, mx.bfloat16),
    ]

    for label, kind, bits, gs, dtype in configs:
        print(f"  -> Sweeping {label} (K={K}, N={N}) across {len(m_values)} M values...")
        pool_cache = make_qpool(N, K, bits, gs, dtype=dtype) if kind == "quant" else None

        for M in m_values:
            if kind == "quant":
                med, iqr, nbytes, gbps, gflops = time_qmm_once(
                    M, K, N, bits, gs, dtype=dtype, pool_cache=pool_cache
                )
            else:
                med, iqr, nbytes, gbps, gflops = time_dense_once(M, K, N, dtype=dtype)

            rows.append(
                {
                    "config": label,
                    "kind": kind,
                    "dtype": str(dtype).split(".")[-1],
                    "bits": bits,
                    "group_size": gs,
                    "M": M,
                    "K": K,
                    "N": N,
                    "weight_bytes": nbytes,
                    "median_ms": round(med * 1e3, 5),
                    "iqr_ms": round(iqr * 1e3, 5),
                    "ms_per_token": round((med * 1e3) / M, 6),
                    "weight_gbps": round(gbps, 2),
                    "gflops": round(gflops, 2),
                }
            )

        if pool_cache is not None:
            del pool_cache
            mx.clear_cache()
        if cooldown > 0:
            time.sleep(cooldown)

    write_csv("m_switch.csv", list(rows[0].keys()), rows)


# ---------------------------------------------------------------------------
# PART 2: Quantized bits x group_size x M x shape grid
# ---------------------------------------------------------------------------
def run_quant_grid(cooldown):
    print("=== PART: quant_grid (bits x group_size x M x LLM shapes) ===")
    shapes = [
        ("attn_2048", 2048, 2048),
        ("mlp_2048_6144", 2048, 6144),
        ("large_4096", 4096, 4096),
    ]
    m_values = [1, 4, 16, 64, 512]
    rows = []

    for shape_name, K, N in shapes:
        print(f"  -> Shape {shape_name} (K={K}, N={N})")
        for bits in [2, 3, 4, 6, 8]:
            for gs in [32, 64, 128]:
                try:
                    pool_cache = make_qpool(N, K, bits, gs, dtype=mx.float16)
                except Exception as e:
                    print(f"     [skip] bits={bits} gs={gs}: {e}")
                    continue

                for M in m_values:
                    med, iqr, nbytes, gbps, gflops = time_qmm_once(
                        M, K, N, bits, gs, dtype=mx.float16, pool_cache=pool_cache
                    )
                    rows.append(
                        {
                            "shape_name": shape_name,
                            "bits": bits,
                            "group_size": gs,
                            "M": M,
                            "K": K,
                            "N": N,
                            "weight_bytes": nbytes,
                            "median_ms": round(med * 1e3, 5),
                            "iqr_ms": round(iqr * 1e3, 5),
                            "weight_gbps": round(gbps, 2),
                            "gflops": round(gflops, 2),
                        }
                    )

                del pool_cache
                mx.clear_cache()
        if cooldown > 0:
            time.sleep(cooldown)

    write_csv("quant_grid.csv", list(rows[0].keys()), rows)


# ---------------------------------------------------------------------------
# PART 3: Dense fp16/bf16 cliff neighbors + 2D K x N heat-map grid
# ---------------------------------------------------------------------------
def run_dense_cliffs(cooldown):
    print("=== PART: dense_cliffs (1D cliff neighbors + 2D heat-map grid) ===")

    # 3A. 1D high-resolution cliff scan around multiples of 128/256
    anchors = [1024, 1536, 2048, 3072, 4096, 6144, 8192]
    dims = set(range(1024, 8193, 256))
    for a in anchors:
        for delta in (-32, -8, -1, 0, 1, 8, 32):
            v = a + delta
            if 512 <= v <= 8448:
                dims.add(v)
    dims = sorted(dims)

    cliff_rows = []
    for dtype_name, dtype in [("fp16", mx.float16), ("bf16", mx.bfloat16)]:
        for M in [1, 64, 512]:
            print(f"  -> 1D K-sweep ({dtype_name}, M={M}, N=2048, {len(dims)} sizes)")
            for K in dims:
                med, iqr, nbytes, gbps, gflops = time_dense_once(M, K, 2048, dtype=dtype)
                cliff_rows.append(
                    {
                        "sweep_axis": "K",
                        "dtype": dtype_name,
                        "M": M,
                        "K": K,
                        "N": 2048,
                        "median_ms": round(med * 1e3, 5),
                        "iqr_ms": round(iqr * 1e3, 5),
                        "weight_gbps": round(gbps, 2),
                        "gflops": round(gflops, 2),
                    }
                )
            print(f"  -> 1D N-sweep ({dtype_name}, M={M}, K=2048, {len(dims)} sizes)")
            for N in dims:
                med, iqr, nbytes, gbps, gflops = time_dense_once(M, 2048, N, dtype=dtype)
                cliff_rows.append(
                    {
                        "sweep_axis": "N",
                        "dtype": dtype_name,
                        "M": M,
                        "K": 2048,
                        "N": N,
                        "median_ms": round(med * 1e3, 5),
                        "iqr_ms": round(iqr * 1e3, 5),
                        "weight_gbps": round(gbps, 2),
                        "gflops": round(gflops, 2),
                    }
                )
            if cooldown > 0:
                time.sleep(cooldown)

    write_csv("dense_cliffs.csv", list(cliff_rows[0].keys()), cliff_rows)

    # 3B. 2D heat-map grid (K x N) for dense fp16 (M=512) and 4-bit gs=64 (M=1, M=512)
    grid_vals = [1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192]
    hm_rows = []
    print(f"  -> 2D heat-map grid ({len(grid_vals)}x{len(grid_vals)} = {len(grid_vals)**2} shapes)")

    for K in grid_vals:
        for N in grid_vals:
            med, iqr, nbytes, gbps, gflops = time_dense_once(512, K, N, dtype=mx.float16)
            hm_rows.append(
                {
                    "mode": "fp16_prefill",
                    "M": 512,
                    "K": K,
                    "N": N,
                    "median_ms": round(med * 1e3, 5),
                    "iqr_ms": round(iqr * 1e3, 5),
                    "weight_gbps": round(gbps, 2),
                    "gflops": round(gflops, 2),
                }
            )

            pool_cache = make_qpool(N, K, bits=4, gs=64, dtype=mx.float16)
            for M, m_label in [(1, "q4_decode"), (512, "q4_prefill")]:
                med, iqr, nbytes, gbps, gflops = time_qmm_once(
                    M, K, N, bits=4, gs=64, dtype=mx.float16, pool_cache=pool_cache
                )
                hm_rows.append(
                    {
                        "mode": m_label,
                        "M": M,
                        "K": K,
                        "N": N,
                        "median_ms": round(med * 1e3, 5),
                        "iqr_ms": round(iqr * 1e3, 5),
                        "weight_gbps": round(gbps, 2),
                        "gflops": round(gflops, 2),
                    }
                )
            del pool_cache
            mx.clear_cache()

        if cooldown > 0:
            time.sleep(max(1, cooldown // 2))

    write_csv("heatmap_2d.csv", list(hm_rows[0].keys()), hm_rows)


# ---------------------------------------------------------------------------
# PART 4: Transformer-block shapes (SDPA head_dim/GQA, SwiGLU MLP, LM-head)
# ---------------------------------------------------------------------------
def run_transformer(cooldown):
    print("=== PART: transformer (SDPA head_dim/GQA, MLP ratios, LM-head vocab) ===")
    rows = []

    # 4A. Attention head_dim & GQA ratios
    print("  -> Sweeping SDPA head_dim x GQA ratio (prefill T=512 & decode T_kv=2048)")
    hidden_approx = 2048
    for head_dim in [64, 80, 96, 128, 256]:
        n_q = max(8, round(hidden_approx / head_dim))
        # Ensure n_q is divisible by common GQA ratios where possible
        for gqa in [1, 2, 4, 8]:
            if n_q % gqa != 0:
                continue
            n_kv = n_q // gqa
            scale = head_dim ** -0.5

            # Prefill: T_q=512, T_kv=512, causal
            for phase, t_q, t_kv, mask in [
                ("sdpa_prefill_512", 512, 512, "causal"),
                ("sdpa_decode_kv2048", 1, 2048, None),
            ]:
                try:
                    q = mx.random.normal((1, n_q, t_q, head_dim)).astype(mx.float16)
                    k = mx.random.normal((1, n_kv, t_kv, head_dim)).astype(mx.float16)
                    v = mx.random.normal((1, n_kv, t_kv, head_dim)).astype(mx.float16)
                    mx.eval(q, k, v)

                    inner = 10 if t_q == 1 else 3
                    def run_sdpa():
                        return [
                            mx.fast.scaled_dot_product_attention(
                                q, k, v, scale=scale, mask=mask
                            )
                            for _ in range(inner)
                        ]

                    med_b, iqr_b = bench(run_sdpa)
                    med = med_b / inner
                    iqr = iqr_b / inner
                    # Approx FLOPs for QK^T + AV (halved for causal prefill)
                    flops = 4.0 * n_q * t_q * t_kv * head_dim * (0.5 if mask == "causal" else 1.0)
                    kv_bytes = k.nbytes + v.nbytes
                    rows.append(
                        {
                            "block": phase,
                            "param_a": f"head_dim={head_dim}",
                            "param_b": f"n_q={n_q}_n_kv={n_kv}_gqa={gqa}",
                            "M": t_q,
                            "K": head_dim,
                            "N": t_kv,
                            "median_ms": round(med * 1e3, 5),
                            "iqr_ms": round(iqr * 1e3, 5),
                            "weight_gbps": round(kv_bytes / med / 1e9, 2),
                            "gflops": round(flops / med / 1e9, 2),
                        }
                    )
                    del q, k, v
                    mx.clear_cache()
                except Exception as e:
                    print(f"     [skip] {phase} head_dim={head_dim} gqa={gqa}: {e}")

    if cooldown > 0:
        time.sleep(cooldown)

    # 4B. SwiGLU MLP expansion ratios (4-bit gs=64): raw vs snapped to 128
    print("  -> Sweeping MLP expansion ratios {2.5, 2.667, 3.0, 3.5, 4.0} (4-bit gs=64)")
    for hidden in [1024, 1536, 2048]:
        for ratio in [2.5, 2.667, 3.0, 3.5, 4.0]:
            inter_raw = int(round(hidden * ratio))
            # For down_proj, K=inter must be divisible by group_size=64
            inter_64 = ((inter_raw + 32) // 64) * 64
            inter_128 = ((inter_raw + 64) // 128) * 128
            tested = sorted({inter_64, inter_128})

            for inter in tested:
                # Benchmark full SwiGLU projection trio (gate, up, down) at M=1 and M=512
                for M in [1, 512]:
                    wg = mx.random.normal((inter, hidden)).astype(mx.float16)
                    wu = mx.random.normal((inter, hidden)).astype(mx.float16)
                    wd = mx.random.normal((hidden, inter)).astype(mx.float16)
                    qg, sg, bg = mx.quantize(wg, group_size=64, bits=4)
                    qu, su, bu = mx.quantize(wu, group_size=64, bits=4)
                    qd, sd, bd = mx.quantize(wd, group_size=64, bits=4)
                    x = mx.random.normal((M, hidden)).astype(mx.float16)
                    mx.eval(qg, sg, bg, qu, su, bu, qd, sd, bd, x)
                    del wg, wu, wd

                    nbytes = (
                        qg.nbytes + sg.nbytes + bg.nbytes
                        + qu.nbytes + su.nbytes + bu.nbytes
                        + qd.nbytes + sd.nbytes + bd.nbytes
                    )
                    inner = 8 if M == 1 else 2

                    def run_mlp():
                        outs = []
                        for _ in range(inner):
                            g = mx.quantized_matmul(x, qg, sg, bg, transpose=True, group_size=64, bits=4)
                            u = mx.quantized_matmul(x, qu, su, bu, transpose=True, group_size=64, bits=4)
                            h = (g * mx.sigmoid(g)) * u
                            outs.append(
                                mx.quantized_matmul(h, qd, sd, bd, transpose=True, group_size=64, bits=4)
                            )
                        return outs

                    med_b, iqr_b = bench(run_mlp)
                    med = med_b / inner
                    iqr = iqr_b / inner
                    flops = 3.0 * 2.0 * M * hidden * inter
                    rows.append(
                        {
                            "block": f"swiglu_mlp_q4_M{M}",
                            "param_a": f"hidden={hidden}_ratio={ratio}",
                            "param_b": f"inter={inter}_mod128={inter % 128}",
                            "M": M,
                            "K": hidden,
                            "N": inter,
                            "median_ms": round(med * 1e3, 5),
                            "iqr_ms": round(iqr * 1e3, 5),
                            "weight_gbps": round(nbytes / med / 1e9, 2),
                            "gflops": round(flops / med / 1e9, 2),
                        }
                    )
                    del qg, sg, bg, qu, su, bu, qd, sd, bd, x
                    mx.clear_cache()

    if cooldown > 0:
        time.sleep(cooldown)

    # 4C. LM-head vocabulary sizes (4-bit gs=64 and fp16)
    print("  -> Sweeping LM-head vocab sizes {32000, 50257, 100352, 151936, 262144}")
    K = 2048
    for vocab in [32000, 50257, 100352, 151936, 262144]:
        # Also test next multiple of 128 if vocab isn't already one
        padded = ((vocab + 127) // 128) * 128
        candidates = [vocab] if padded == vocab else [vocab, padded]

        for V in candidates:
            # 4-bit LM-head (M=1 decode & M=64)
            pool_cache = make_qpool(V, K, bits=4, gs=64, dtype=mx.float16, max_pool=4)
            for M in [1, 64]:
                med, iqr, nbytes, gbps, gflops = time_qmm_once(
                    M, K, V, bits=4, gs=64, dtype=mx.float16, pool_cache=pool_cache
                )
                rows.append(
                    {
                        "block": f"lm_head_q4_M{M}",
                        "param_a": f"base_vocab={vocab}",
                        "param_b": f"V={V}_mod128={V % 128}",
                        "M": M,
                        "K": K,
                        "N": V,
                        "median_ms": round(med * 1e3, 5),
                        "iqr_ms": round(iqr * 1e3, 5),
                        "weight_gbps": round(gbps, 2),
                        "gflops": round(gflops, 2),
                    }
                )
            del pool_cache
            mx.clear_cache()

            # fp16 LM-head (M=1 decode only to keep memory well under 1.5 GB)
            med, iqr, nbytes, gbps, gflops = time_dense_once(1, K, V, dtype=mx.float16)
            rows.append(
                {
                    "block": "lm_head_fp16_M1",
                    "param_a": f"base_vocab={vocab}",
                    "param_b": f"V={V}_mod128={V % 128}",
                    "M": 1,
                    "K": K,
                    "N": V,
                    "median_ms": round(med * 1e3, 5),
                    "iqr_ms": round(iqr * 1e3, 5),
                    "weight_gbps": round(gbps, 2),
                    "gflops": round(gflops, 2),
                }
            )

    write_csv("transformer_blocks.csv", list(rows[0].keys()), rows)


def main():
    parser = argparse.ArgumentParser(description="E1 MLX M3 Shape Atlas Sweep")
    parser.add_argument(
        "--part",
        choices=["m_switch", "quant_grid", "dense_cliffs", "transformer", "all"],
        required=True,
        help="Which atlas section to run",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=3,
        help="Seconds to pause between sub-sweeps so the fanless Air stays cool",
    )
    args = parser.parse_args()

    mx.reset_peak_memory()
    save_env_metadata()
    t_start = time.perf_counter()

    if args.part in ("m_switch", "all"):
        run_m_switch(args.cooldown)
    if args.part in ("quant_grid", "all"):
        run_quant_grid(args.cooldown)
    if args.part in ("dense_cliffs", "all"):
        run_dense_cliffs(args.cooldown)
    if args.part in ("transformer", "all"):
        run_transformer(args.cooldown)

    elapsed = time.perf_counter() - t_start
    print(f"\nDone in {elapsed:.1f}s | Peak MLX memory: {mx.get_peak_memory() / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
