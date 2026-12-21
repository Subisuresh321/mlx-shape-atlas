# mlx-shape-atlas (Apple M3, 8 GB Air)

**Headline number:** In a full 34-layer, 4-bit (~0.5B) decoder on an 8-core Apple M3 (`MLX 0.32.5`), stepping from **`M=16 → 17` tokens** increases forward-pass latency by **+63.0%** (`14.32 → 23.34 ms`) and drops throughput by **-34.8%** (`1117 → 728 tok/s`).

![End-to-end M3 batch cliffs](figures/e1_e2e_batch_cliff.png)

A shape-resolved performance atlas, raw dataset (`1,800+` measurements), and config linter (`shape_lint.py`) mapping where an **8-core Apple M3 GPU** hits throughput cliffs under **Apple MLX**.

---

## Reproduce in Three Commands

```bash
pip install -r requirements.txt
python3 sweep_atlas.py --part all && python3 validate_models.py
python3 plot_atlas.py && python3 plot_e2e.py

```

Lint any model `config.json` (or custom dimensions) for M3-friendliness:

```bash
python3 shape_lint.py --hidden-size 1434 --intermediate-size 5504 --vocab-size 50257 --head-dim 256

```

---

## Measured M3 Design Rules (`MLX 0.32.5`, 8-Core GPU)

| # | Rule | Measured Effect Size | Where It Matters |
| --- | --- | --- | --- |
| 1 | **Snap batch / draft sizes `M` to `8`, `16`, or `32`** | `M=16→17` adds **+86.4%** kernel time (**+63.0%** full-model step); `M=32→33` adds **+97.3%** kernel time (**+63.8%** full-model step) | Speculative decoding (`draft_tokens = 7, 15, 31`) & batched local serving |
| 2 | **Avoid `6-bit, group_size=32`** | `0.1939 ms` (`56.8 GB/s`) vs `6-bit gs=64` at `0.1695 ms` (**+14.4% slower**) and slower than `8-bit gs=128` at `0.1929 ms` in initial sweeps | Local quantization recipes |
| 3 | **Keep `head_dim ≤ 128` for prefill** | `head_dim=256` drops isolated SDPA prefill **-48.2%** (`1727 → 894 GF/s`) and full-model 0.5B prefill **-6.1%** (`fp16`) / **-3.8%** (`4-bit`) | Model architecture & head pruning |
| 4 | **Align `hidden_size` / `intermediate_size` to 128 (or at least `group_size`)** | Unaligned `N=1025` drops dense `M=512` prefill **-7.1% to -7.7%**; a `492.3M` unaligned model ran **3.9–4.3% slower** than a `496.3M` aligned model | Structured pruning & custom small LLMs |
| 5 | **Don't waste RAM padding `vocab_size` solely for 4-bit decode** | `50257 → 50304` saves **4.7%** on `fp16` `M=1` LM-head (`2.739 → 2.610 ms`), but only **0.7%** on 4-bit `M=1` (`0.900 → 0.893 ms`) | Tokenizer & LM-head tuning |
| 6 | **Budget real 4-bit bandwidth at ~55–88 GB/s, not 100 GB/s** | Small `2048×2048` 4-bit layers hit **~55–58 GB/s**; large LM-heads (`V=262K`) reach **87.7 GB/s** | Capacity planning on 8 GB Macs/iPhones |

---

## Visual Atlas

| Batch-Size Kernel Switchover | 2D `K x N` Throughput Heat-Maps |
| :---: | :---: |
| ![M Switchover](figures/e1_m_switch_cliffs.png) | ![2D Heatmaps](figures/e1_heatmaps_2d.png) |

---

## Pinned Environment & Methodology

* **Hardware:** MacBook Air M3, 8-core GPU (`applegpu_g15g`), 8 GB unified memory, AC Power
* **Software:** macOS `26.5.2` (Build `25F84`), Apple MLX `0.32.5` (full metadata in `atlas/env.json`)
* **Timing harness:** Warm-up + 20 repeats (median + IQR; median relative jitter `0.36%–3.06%` across all CSVs); ~40 MB rotating weight pool for small `M` to flush L2/SLC cache and amortize Metal sync overhead; end-to-end validation uses 7–11 repeats on three equal-parameter (~495M) decoders.

## Limitations

* **Hardware & version specific:** Measurements apply to an **8-core M3** on **MLX 0.32.5**. Core counts (10-core M3, M4 Pro, M5 Neural Accelerators) and future MLX Metal kernel heuristics will shift exact cliff locations.
* **Throughput only:** End-to-end validation uses random-weight decoders to isolate shape effects; it does not evaluate model accuracy.
* **Prior-art note:** No public shape-resolved MLX cliff atlas for M3-class hardware was located in searches as of December 2026.

## License

MIT
