# mlx-shape-atlas (Apple M3, 8 GB Air)

**Headline number:** In a full 34-layer, 4-bit (~0.5B) decoder on an 8-core Apple M3 (`MLX 0.32.5`, `(B=1, T=M, KV=512)` verification shape), stepping from **`M=16 -> 17` tokens** increases forward-pass latency by **+73.2%** (`13.75 -> 23.81 ms`) and shifts effective throughput by **-38.6%** (`1,164 -> 714 tok/s`).

![End-to-end M3 batch cliffs](figures/e1_e2e_batch_cliff.png)

A shape-resolved performance atlas, raw dataset (`1,800+` measurements), end-to-end ~0.5B decoder validation, and config linter (`shape_lint.py`) mapping where an **8-core Apple M3 GPU** hits throughput cliffs under **Apple MLX**.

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
| :-: | :--- | :--- | :--- |
| 1 | **Snap verification / batch step `M` to `8`, `16`, or `32`** | `M=16->17` adds **+79.8%** kernel time (**+73.2%** full-model step); `M=32->33` adds **+73.5%** kernel time (**+58.0%** full-model step) | Speculative decoding (`draft_tokens = 7, 15, 31`) & chunked forward steps |
| 2 | **Account for the `group_size=32` latency tax by bit width** | Tightening `gs=64 -> 32` at `M=1` (`2048x6144`) adds only **+4.9%** latency on 4-bit, but **+14.4%** on 6-bit (`0.1695 -> 0.1939 ms`), **+15.1%** on 8-bit, and **+29.5%** on 2-bit (`quant_grid.csv`) | Local quantization recipes |
| 3 | **Keep `head_dim <= 128` for prefill** | `head_dim=256` drops isolated SDPA prefill (`T=512, GQA=1`) **-48.2%** vs `d=64` (`1727 -> 894 GF/s`; **-40.8%** vs `d=128`) while `M=1` decode (`T_kv=2048`) stays fast (`91.4 GB/s`); full-model 0.5B prefill drops **-6.2%** (`fp16`) / **-3.9%** (`4-bit`) | Model architecture & head pruning |
| 4 | **Align `hidden_size` / `intermediate_size` to 128 (or at least `group_size`)** | Unaligned `N=1025` drops dense `M=512` prefill **-7.1% (`fp16`) to -7.7% (`bf16`)**; a `492.3M` unaligned bundle ran **5.6%** slower in prefill and **4.1%** slower in decode than a `496.3M` aligned baseline | Structured pruning & custom small LLMs |
| 5 | **Don't waste RAM padding `vocab_size` solely for 4-bit decode** | `50257 -> 50304` (`K=2048`) saves **4.7%** on `fp16` `M=1` LM-head (`2.739 -> 2.610 ms`), but only **0.7%** on 4-bit `M=1` (`0.900 -> 0.893 ms`); `bf16` matches `fp16` on dense `M=512` (`2331.5` vs `2332.9 GF/s`) | Tokenizer & dtype choices |
| 6 | **Budget real 4-bit bandwidth at ~55-88 GB/s, not 100 GB/s** | Small `2048x2048` 4-bit layers hit **~55-58 GB/s**; large LM-heads (`V=262K`) reach **87.7 GB/s** | Capacity planning on 8 GB Macs/iPhones |

---

## End-to-End ~0.5B Validation Summary

| Model | Params | Precision | Prefill (512 tok) | Decode (`M=1`) | Peak Inference RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A_m3_good` (`H=1024, I=3584, head_dim=64`) | 496.31M | `fp16` | 2285.6 tok/s | 70.3 tok/s | 1.378 GB |
| `B_bad_headdim256` (`head_dim=256, n_q=4, n_kv=1`) | 496.31M | `fp16` | 2144.7 tok/s (-6.2%) | 69.3 tok/s (-1.4%) | 1.338 GB |
| `C_bad_unaligned` (`H=1032, I=3592, d=80, V=50257`) | 492.34M | `fp16` | 2157.4 tok/s (-5.6%) | 67.4 tok/s (-4.1%) | 1.419 GB |
| `A_m3_good` | 496.31M | `4-bit gs=64` | 2087.0 tok/s | 197.9 tok/s | 0.716 GB |
| `B_bad_headdim256` | 496.31M | `4-bit gs=64` | 2006.0 tok/s (-3.9%) | 191.6 tok/s (-3.2%) | 0.675 GB |

---

## Visual Atlas

| Batch-Size Kernel Switchover | 2D `K x N` Throughput Heat-Maps |
| :---: | :---: |
| ![M Switchover](figures/e1_m_switch_cliffs.png) | ![2D Heatmaps](figures/e1_heatmaps_2d.png) |

---

## Pinned Environment & Methodology

* **Hardware:** MacBook Air M3, 8-core GPU (`applegpu_g15g`), 8 GB unified memory, AC Power
* **Software:** macOS `26.5.2` (Build `25F84`), Apple MLX `0.32.5` (full metadata in `atlas/env.json`)
* **Timing harness:** Warm-up + 20 repeats (median + IQR); consistent ~40 MB rotating weight pool across `M = 1..65` to flush L2/SLC cache and amortize Metal sync overhead; end-to-end validation uses 7-11 repeats on three equal-parameter (~495M) decoders with `mx.reset_peak_memory()` called after weight quantization to isolate steady-state inference memory.

## Limitations

* **Hardware & version specific:** Measurements apply to an **8-core M3** on **MLX 0.32.5** (no M5 NAX). Core counts and future MLX Metal kernel dispatch heuristics shift exact cliff locations.
* **Throughput only:** End-to-end validation uses random-weight decoders to isolate shape effects; it does not evaluate model accuracy.
* **Head-count coupling:** Holding `hidden_size=1024` and `GQA=4` fixed for `B_bad_headdim256` reduces head count (`n_q=4, n_kv=1`), which also lowers head-level parallelism across 8 GPU cores alongside SDPA prefill routing.

## License

MIT
