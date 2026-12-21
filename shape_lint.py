import argparse
import json
import sys


def nearest_mult(val, step):
    if val is None or val <= 0:
        return val
    return int(round(val / step) * step)


def lint_config(cfg, bits=4, group_size=64):
    # Support standard HF & Qwen-style configs
    text_cfg = cfg.get("text_config", cfg)
    hidden = text_cfg.get("hidden_size")
    inter = text_cfg.get("intermediate_size")
    vocab = text_cfg.get("vocab_size")
    head_dim = text_cfg.get("head_dim")
    num_heads = text_cfg.get("num_attention_heads")
    if head_dim is None and hidden and num_heads:
        head_dim = hidden // num_heads

    findings = []
    score = 100

    if hidden is not None:
        h128 = nearest_mult(hidden, 128)
        if hidden % 128 != 0:
            penalty = 12 if abs(hidden - h128) <= 8 else 6
            score -= penalty
            findings.append(
                ("WARN", f"hidden_size={hidden} is not a multiple of 128 (nearest={h128}, -{penalty} pts)")
            )
        else:
            findings.append(("PASS", f"hidden_size={hidden} is 128-aligned"))

    if inter is not None:
        i128 = nearest_mult(inter, 128)
        if inter % group_size != 0:
            score -= 15
            findings.append(("FAIL", f"intermediate_size={inter} is not divisible by group_size={group_size}"))
        elif inter % 128 != 0:
            score -= 6
            findings.append(
                ("INFO", f"intermediate_size={inter} is group_size-aligned (nearest 128={i128}; 4-bit M=1 stays smooth)")
            )
        else:
            findings.append(("PASS", f"intermediate_size={inter} is 128-aligned"))

    if head_dim is not None:
        if head_dim >= 256:
            score -= 20
            findings.append(
                ("WARN", f"head_dim={head_dim} hit ~48% lower SDPA prefill GF/s vs head_dim<=128 on M3 (-20 pts)")
            )
        elif head_dim % 64 != 0:
            score -= 8
            findings.append(("WARN", f"head_dim={head_dim} is non-standard vs {64, 96, 128} (-8 pts)"))
        else:
            findings.append(("PASS", f"head_dim={head_dim} is in fast range"))

    if vocab is not None:
        v128 = nearest_mult(vocab, 128)
        if vocab % 128 != 0:
            # Measured: unaligned vocab costs ~4.7% on fp16 M=1 LM-head, minimal on 4-bit M=1
            penalty = 3 if bits >= 8 else 1
            score -= penalty
            findings.append(
                ("INFO", f"vocab_size={vocab} (next 128-mult={v128}; minor cost on 4-bit decode, ~4.7% on fp16 M=1)")
            )
        else:
            findings.append(("PASS", f"vocab_size={vocab} is 128-aligned"))

    if bits == 6 and group_size == 32:
        score -= 10
        findings.append(
            ("WARN", "6-bit with group_size=32 showed ~13-19% lower M=1 decode BW than gs=64/128 on M3 (-10 pts)")
        )

    score = max(0, min(100, score))
    return score, findings


def main():
    parser = argparse.ArgumentParser(description="Lint model dimensions for Apple M3 + MLX")
    parser.add_argument("config_json", nargs="?", help="Path to model config.json")
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--intermediate-size", type=int)
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--head-dim", type=int)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()

    cfg = {}
    if args.config_json:
        with open(args.config_json) as f:
            cfg = json.load(f)

    for key, val in [
        ("hidden_size", args.hidden_size),
        ("intermediate_size", args.intermediate_size),
        ("vocab_size", args.vocab_size),
        ("head_dim", args.head_dim),
    ]:
        if val is not None:
            cfg[key] = val

    if not cfg:
        parser.print_help()
        sys.exit(1)

    score, findings = lint_config(cfg, bits=args.bits, group_size=args.group_size)
    print(f"M3 Shape Score (MLX 0.32.5, {args.bits}-bit, gs={args.group_size}): {score}/100")
    for level, msg in findings:
        print(f"  [{level}] {msg}")


if __name__ == "__main__":
    main()
