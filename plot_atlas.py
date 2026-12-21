import csv
import os
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})


def read_csv(name):
    with open(os.path.join("atlas", name)) as f:
        return list(csv.DictReader(f))


# 1. Batch-size M switchover cliffs (M = 1..65)
ms = read_csv("m_switch.csv")
by_cfg = defaultdict(list)
for r in ms:
    m = int(r["M"])
    if 1 <= m <= 65:
        by_cfg[r["config"]].append((m, float(r["median_ms"]), float(r["gflops"])))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for cfg, pts in by_cfg.items():
    pts.sort()
    ms_x = [p[0] for p in pts]
    ms_y = [p[1] for p in pts]
    gf_y = [p[2] for p in pts]
    ax1.plot(ms_x, ms_y, marker="o", markersize=3, linewidth=1.6, label=cfg)
    ax2.plot(ms_x, gf_y, marker="o", markersize=3, linewidth=1.6, label=cfg)

for b in [8, 16, 32]:
    ax1.axvline(b + 0.5, color="crimson", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.axvline(b + 0.5, color="crimson", linestyle="--", linewidth=0.9, alpha=0.7)

ax1.set_ylabel("Latency (ms)")
ax1.set_title("E1 M3 (8-Core GPU, MLX 0.32.5): Batch-Size M Kernel Switchover Cliffs (K=2048, N=6144)")
ax1.legend(loc="upper left")
ax2.set_xlabel("Batch / Token Count M")
ax2.set_ylabel("Throughput (GFLOP/s)")
fig.tight_layout()
fig.savefig("figures/e1_m_switch_cliffs.png", dpi=180)
plt.close(fig)

# 2. 2D Heat-map: 4-bit Decode (M=1, GB/s) and Dense fp16 Prefill (M=512, GF/s)
hm = read_csv("heatmap_2d.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, mode, metric, label in [
    (axes[0], "q4_decode", "weight_gbps", "4-bit Decode BW (GB/s, M=1)"),
    (axes[1], "fp16_prefill", "gflops", "FP16 Prefill Compute (GF/s, M=512)"),
]:
    sub = [r for r in hm if r["mode"] == mode]
    ks = sorted({int(r["K"]) for r in sub})
    ns = sorted({int(r["N"]) for r in sub})
    grid = np.zeros((len(ks), len(ns)))
    idx_k = {k: i for i, k in enumerate(ks)}
    idx_n = {n: j for j, n in enumerate(ns)}
    for r in sub:
        grid[idx_k[int(r["K"])], idx_n[int(r["N"])]] = float(r[metric])

    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([str(n) for n in ns], rotation=45, ha="right")
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels([str(k) for k in ks])
    ax.set_xlabel("N (Output Dim)")
    ax.set_ylabel("K (Input Dim)")
    ax.set_title(label)
    fig.colorbar(im, ax=ax, shrink=0.85)

fig.tight_layout()
fig.savefig("figures/e1_heatmaps_2d.png", dpi=180)
plt.close(fig)

# 3. Quantization Grid (M=1 GB/s) & SDPA head_dim prefill
qg = [r for r in read_csv("quant_grid.csv") if int(r["M"]) == 1 and r["shape_name"] == "mlp_2048_6144"]
bits_list = [2, 3, 4, 6, 8]
gs_list = [32, 64, 128]
q_map = {(int(r["bits"]), int(r["group_size"])): float(r["weight_gbps"]) for r in qg}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
x = np.arange(len(bits_list))
width = 0.25
for i, gs in enumerate(gs_list):
    vals = [q_map.get((b, gs), 0.0) for b in bits_list]
    ax1.bar(x + (i - 1) * width, vals, width=width, label=f"group_size={gs}")
ax1.set_xticks(x)
ax1.set_xticklabels([f"{b}-bit" for b in bits_list])
ax1.set_ylabel("Effective Weight BW (GB/s, M=1)")
ax1.set_title("Quantization Format BW (K=2048, N=6144)")
ax1.legend()

tb = [r for r in read_csv("transformer_blocks.csv") if r["block"] == "sdpa_prefill_512" and "gqa=1" in r["param_b"]]
tb.sort(key=lambda r: int(r["K"]))
hdims = [int(r["K"]) for r in tb]
hgf = [float(r["gflops"]) for r in tb]
ax2.plot([str(d) for d in hdims], hgf, marker="s", linewidth=2, color="teal")
ax2.set_xlabel("Attention head_dim (T=512, GQA=1)")
ax2.set_ylabel("SDPA Throughput (GFLOP/s)")
ax2.set_title("Attention Head Dimension Scaling")

fig.tight_layout()
fig.savefig("figures/e1_quant_and_sdpa.png", dpi=180)
plt.close(fig)
print("Saved charts to figures/")
