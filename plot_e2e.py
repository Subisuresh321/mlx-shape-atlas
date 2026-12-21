import csv
import matplotlib.pyplot as plt

with open("atlas/e2e_batch_cliff.csv") as f:
    rows = list(csv.DictReader(f))

ms = [int(r["M"]) for r in rows]
step_ms = [float(r["step_ms"]) for r in rows]
tok_s = [float(r["tok_s"]) for r in rows]
labels = [str(m) for m in ms]
colors = ["#2a9d8f" if m in (1, 4, 8, 16, 32) else "#e63946" for m in ms]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

bars1 = ax1.bar(labels, step_ms, color=colors)
ax1.set_title("Full 0.5B 4-bit Forward Step Latency (KV=512)")
ax1.set_xlabel("Tokens Verified / Batched per Step (M)")
ax1.set_ylabel("Step Latency (ms) — Lower is Better")
ax1.grid(axis="y", alpha=0.25)
for bar, val in zip(bars1, step_ms):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.8, f"{val:.1f}ms", ha="center", va="bottom", fontsize=8)

bars2 = ax2.bar(labels, tok_s, color=colors)
ax2.set_title("Full 0.5B 4-bit Effective Throughput (KV=512)")
ax2.set_xlabel("Tokens Verified / Batched per Step (M)")
ax2.set_ylabel("Throughput (tok/s) — Higher is Better")
ax2.grid(axis="y", alpha=0.25)
for bar, val in zip(bars2, tok_s):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 20, f"{val:.0f}", ha="center", va="bottom", fontsize=8)

fig.suptitle("Apple M3 (8-Core GPU, 8 GB Air, MLX 0.32.5): +1 Token Past 8/16/32 Triggers Up to +64% Latency", fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig("figures/e1_e2e_batch_cliff.png", dpi=180)
plt.close(fig)
print("Saved figures/e1_e2e_batch_cliff.png")
