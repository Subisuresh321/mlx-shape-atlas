import csv
import statistics
from collections import defaultdict


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


print("=== 0. DATA QUALITY / JITTER AUDIT ===")
for fn in [
    "atlas/m_switch.csv",
    "atlas/quant_grid.csv",
    "atlas/dense_cliffs.csv",
    "atlas/heatmap_2d.csv",
    "atlas/transformer_blocks.csv",
]:
    rows = read_csv(fn)
    rels = [float(r["iqr_ms"]) / float(r["median_ms"]) * 100 for r in rows]
    noisy = sum(1 for p in rels if p > 10.0)
    print(
        f"  {fn:<28} rows={len(rows):3d} | med_jitter={statistics.median(rels):4.2f}% "
        f"| p95={sorted(rels)[int(len(rels)*0.95)]:5.2f}% | >10%: {noisy}"
    )


print("\n=== 1. BATCH-SIZE (M) KERNEL SWITCH CLIFFS (m_switch.csv) ===")
ms = read_csv("atlas/m_switch.csv")
by_cfg = defaultdict(list)
for r in ms:
    by_cfg[r["config"]].append(r)

for cfg, rows in by_cfg.items():
    rows.sort(key=lambda r: int(r["M"]))
    cliffs = []
    for a, b in zip(rows, rows[1:]):
        m1, m2 = int(a["M"]), int(b["M"])
        if m2 - m1 != 1:
            continue
        t1, t2 = float(a["median_ms"]), float(b["median_ms"])
        g1, g2 = float(a["gflops"]), float(b["gflops"])
        jump = (t2 - t1) / t1 * 100
        if jump > 12.0:
            cliffs.append((m1, m2, t1, t2, jump, (g2 - g1) / g1 * 100))
    print(f"\n  [{cfg}]")
    if not cliffs:
        print("    No single-step time jumps > 12%")
    for m1, m2, t1, t2, jump, gdrop in cliffs[:8]:
        print(f"    M={m1:2d}->{m2:2d}: {t1:.4f} -> {t2:.4f} ms ({jump:+.1f}% time, {gdrop:+.1f}% GF/s)")


print("\n=== 2. QUANTIZATION GRID (M=1 decode & M=512 prefill, mlp_2048_6144) ===")
qg = [r for r in read_csv("atlas/quant_grid.csv") if r["shape_name"] == "mlp_2048_6144"]
q_by_m = defaultdict(dict)
for r in qg:
    q_by_m[int(r["M"])][(int(r["bits"]), int(r["group_size"]))] = r

print(f"  {'Bits':>4} {'GS':>4} | {'M=1 ms':>8} {'M=1 GB/s':>9} | {'M=512 ms':>8} {'M=512 GF/s':>10}")
print("  " + "-" * 54)
for bits in [2, 3, 4, 6, 8]:
    for gs in [32, 64, 128]:
        r1 = q_by_m[1].get((bits, gs))
        r512 = q_by_m[512].get((bits, gs))
        if r1 and r512:
            print(
                f"  {bits:4d} {gs:4d} | {float(r1['median_ms']):8.4f} {float(r1['weight_gbps']):8.1f}  | "
                f"{float(r512['median_ms']):8.3f} {float(r512['gflops']):10.1f}"
            )


print("\n=== 3. DENSE fp16 vs bf16 & WORST +-1 / +-8 / +-32 CLIFFS (M=512) ===")
dc = [r for r in read_csv("atlas/dense_cliffs.csv") if int(r["M"]) == 512]
for dt in ["fp16", "bf16"]:
    vals = [float(r["gflops"]) for r in dc if r["dtype"] == dt]
    print(f"  {dt} M=512 median: {statistics.median(vals):.1f} GF/s (min={min(vals):.1f}, max={max(vals):.1f})")

lookup = {(r["dtype"], r["sweep_axis"], int(r["K"]), int(r["N"])): float(r["gflops"]) for r in dc}
drops = []
for (dt, axis, k, n), gf in lookup.items():
    dim = k if axis == "K" else n
    anchor = round(dim / 128) * 128
    if dim == anchor:
        continue
    ak, an = (anchor, n) if axis == "K" else (k, anchor)
    if (dt, axis, ak, an) in lookup:
        base = lookup[(dt, axis, ak, an)]
        pct = (gf - base) / base * 100
        drops.append((pct, dt, axis, anchor, dim, base, gf))
drops.sort()
print("  Worst 10 drops vs nearest 128-multiple:")
for pct, dt, axis, anchor, dim, base, gf in drops[:10]:
    print(f"    {dt} {axis}={dim:4d} (vs {anchor:4d}): {gf:6.1f} vs {base:6.1f} GF/s ({pct:+.2f}%)")


print("\n=== 4. TRANSFORMER BLOCKS (SDPA, SwiGLU MLP, LM-head) ===")
tb = read_csv("atlas/transformer_blocks.csv")

print("  -- SDPA prefill (T=512, gqa=1) --")
for r in tb:
    if r["block"] == "sdpa_prefill_512" and "gqa=1" in r["param_b"]:
        print(f"    {r['param_a']:<12} {r['param_b']:<20}: {float(r['median_ms']):7.3f} ms | {float(r['gflops']):6.1f} GF/s")

print("  -- SDPA decode (T_kv=2048, gqa=1) --")
for r in tb:
    if r["block"] == "sdpa_decode_kv2048" and "gqa=1" in r["param_b"]:
        print(f"    {r['param_a']:<12} {r['param_b']:<20}: {float(r['median_ms']):7.4f} ms | {float(r['weight_gbps']):5.1f} GB/s")

print("  -- SwiGLU MLP 4-bit (hidden=2048, M=1 & M=512) --")
for r in tb:
    if r["block"].startswith("swiglu_mlp_q4") and "hidden=2048" in r["param_a"]:
        print(
            f"    {r['block']:<18} {r['param_a']:<24} {r['param_b']:<22}: "
            f"{float(r['median_ms']):7.4f} ms | {float(r['weight_gbps']):5.1f} GB/s | {float(r['gflops']):6.1f} GF/s"
        )

print("  -- LM-head (4-bit M=1, M=64 & fp16 M=1) --")
for r in tb:
    if r["block"].startswith("lm_head_"):
        print(
            f"    {r['block']:<15} {r['param_b']:<22}: "
            f"{float(r['median_ms']):7.4f} ms | {float(r['weight_gbps']):5.1f} GB/s | {float(r['gflops']):6.1f} GF/s"
        )
