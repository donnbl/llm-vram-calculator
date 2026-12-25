#!/usr/bin/env python3
"""
Deterministic LLM VRAM & GQA KV-Cache CLI Calculator
Calculates exact model weights, GQA KV-cache, runtime overhead, fit status,
and estimated tokens/sec across popular consumer GPUs and Apple Silicon Macs.

Full interactive web calculator (62+ models x 28 GPUs): https://vrammeter.com/
Head-to-head GPU comparisons: https://vrammeter.com/compare/
"""
import argparse
import sys

QUANT_BPW = {
    "FP16": 16.0,
    "Q8_0": 8.5,
    "Q6_K": 6.6,
    "Q5_K_M": 5.7,
    "Q4_K_M": 4.85,
    "IQ4_XS": 4.35,
    "Q3_K_M": 3.9,
}

KV_BYTES = {"FP16": 2.0, "Q8_0": 1.0, "Q4_0": 0.5}

MODELS = {
    "qwen4-35b-a3b": {"name": "Qwen4 35B-A3B (MoE)", "params_b": 35.0, "active_b": 3.0, "layers": 40, "kv_heads": 2, "head_dim": 256},
    "deepseek-r1-32b": {"name": "DeepSeek-R1 Distill 32B", "params_b": 32.8, "active_b": 32.8, "layers": 64, "kv_heads": 8, "head_dim": 128},
    "deepseek-r1-14b": {"name": "DeepSeek-R1 Distill 14B", "params_b": 14.8, "active_b": 14.8, "layers": 48, "kv_heads": 8, "head_dim": 128},
    "llama-33-70b": {"name": "Llama 3.3 70B Instruct", "params_b": 70.6, "active_b": 70.6, "layers": 80, "kv_heads": 8, "head_dim": 128},
    "llama-31-8b": {"name": "Llama 3.1 8B Instruct", "params_b": 8.03, "active_b": 8.03, "layers": 32, "kv_heads": 8, "head_dim": 128},
    "qwen3-32b": {"name": "Qwen 3 32B", "params_b": 32.8, "active_b": 32.8, "layers": 64, "kv_heads": 8, "head_dim": 128},
    "gemma3-27b": {"name": "Gemma 3 27B", "params_b": 27.4, "active_b": 27.4, "layers": 62, "kv_heads": 16, "head_dim": 128},
}

GPUS = {
    "rtx-5090": {"name": "RTX 5090 32GB", "usable_gb": 31.2, "bw_gbs": 1792},
    "rtx-5080": {"name": "RTX 5080 16GB", "usable_gb": 15.5, "bw_gbs": 960},
    "rtx-5070-ti": {"name": "RTX 5070 Ti 16GB", "usable_gb": 15.5, "bw_gbs": 896},
    "rtx-5060-ti-16gb": {"name": "RTX 5060 Ti 16GB", "usable_gb": 15.5, "bw_gbs": 448},
    "rtx-4090": {"name": "RTX 4090 24GB", "usable_gb": 23.4, "bw_gbs": 1008},
    "rtx-3090": {"name": "RTX 3090 24GB", "usable_gb": 23.4, "bw_gbs": 936},
    "dual-rtx-3090": {"name": "Dual RTX 3090 48GB", "usable_gb": 46.8, "bw_gbs": 1680},
    "mac-mini-m4-pro-48gb": {"name": "Mac Mini M4 Pro 48GB", "usable_gb": 36.0, "bw_gbs": 273},
    "mac-studio-m4-max-128gb": {"name": "Mac Studio M4 Max 128GB", "usable_gb": 96.0, "bw_gbs": 546},
    "mac-studio-m3-ultra-192gb": {"name": "Mac Studio M3 Ultra 192GB", "usable_gb": 144.0, "bw_gbs": 800},
}


def calculate_vram(params_b: float, active_b: float, layers: int, kv_heads: int, head_dim: int,
                   quant: str = "Q4_K_M", ctx: int = 8192, kv_dtype: str = "Q8_0", gpu_key: str = "rtx-4090"):
    bpw = QUANT_BPW[quant]
    kv_b = KV_BYTES[kv_dtype]
    weights_gb = (params_b * bpw) / 8.0 * 1.04
    active_weights_gb = (active_b * bpw) / 8.0 * 1.04
    kv_gb = (2 * layers * kv_heads * head_dim * kv_b * ctx) / (1024 ** 3)
    overhead_gb = 0.95
    total_gb = weights_gb + kv_gb + overhead_gb
    gpu = GPUS[gpu_key]
    margin = gpu["usable_gb"] - total_gb
    status = "FIT" if margin >= 1.2 else ("TIGHT" if margin >= 0 else "OOM")
    est_tok_s = round((gpu["bw_gbs"] * 0.72) / max(active_weights_gb, 0.5), 1)
    if status == "OOM":
        est_tok_s = round(est_tok_s * 0.22, 1)
    return {
        "weights_gb": round(weights_gb, 2),
        "kv_gb": round(kv_gb, 2),
        "total_gb": round(total_gb, 2),
        "usable_gb": gpu["usable_gb"],
        "status": status,
        "est_tok_s": est_tok_s,
    }


def main():
    ap = argparse.ArgumentParser(description="Deterministic LLM VRAM & GQA KV-Cache Calculator (VRAMMeter.com)")
    ap.add_argument("--model", choices=sorted(MODELS.keys()), help="Preset model slug")
    ap.add_argument("--params", type=float, help="Custom total parameters (billions)")
    ap.add_argument("--active", type=float, help="Custom active parameters (billions, defaults to --params)")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--quant", choices=sorted(QUANT_BPW.keys()), default="Q4_K_M")
    ap.add_argument("--kv", choices=sorted(KV_BYTES.keys()), default="Q8_0")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--gpu", choices=sorted(GPUS.keys()), default="rtx-4090")
    args = ap.parse_args()

    if args.params:
        r = calculate_vram(args.params, args.active or args.params, args.layers, args.kv_heads, args.head_dim,
                           args.quant, args.ctx, args.kv, args.gpu)
        print(f"Custom {args.params}B on {GPUS[args.gpu]['name']} ({args.quant} @ {args.ctx} ctx, {args.kv} KV):")
        print(f"  Weights={r['weights_gb']}GB | KV={r['kv_gb']}GB | Total={r['total_gb']}GB / {r['usable_gb']}GB | {r['status']} | ~{r['est_tok_s']} tok/s")
        return

    keys = [args.model] if args.model else ["qwen4-35b-a3b", "deepseek-r1-32b", "llama-33-70b", "llama-31-8b"]
    print(f"GPU: {GPUS[args.gpu]['name']} (~{GPUS[args.gpu]['usable_gb']} GB usable, {GPUS[args.gpu]['bw_gbs']} GB/s)")
    print(f"Config: {args.quant} | Context={args.ctx:,} | KV-Cache={args.kv}\n")
    for k in keys:
        m = MODELS[k]
        r = calculate_vram(m["params_b"], m["active_b"], m["layers"], m["kv_heads"], m["head_dim"],
                           args.quant, args.ctx, args.kv, args.gpu)
        print(f"  {m['name']:26s} | Weights={r['weights_gb']:5.2f}GB | KV={r['kv_gb']:4.2f}GB | Total={r['total_gb']:5.2f}GB | {r['status']:5s} | ~{r['est_tok_s']} tok/s")
    print("\nInteractive calculator (62+ models x 28 GPUs): https://vrammeter.com/")


if __name__ == "__main__":
    sys.exit(main())
