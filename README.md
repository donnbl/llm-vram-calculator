# LLM VRAM & GQA KV-Cache Calculator (CLI)

Deterministic Python CLI for sizing GPU VRAM, Grouped-Query Attention (GQA) KV-cache memory, and approximate decode speed (`tokens/sec`) before downloading open-weight models or buying hardware.

**[Try the Interactive Web Calculator (62+ Models × 28 GPUs & Macs) → VRAMMeter.com](https://vrammeter.com/)**

## Formula

```text
Total VRAM (GB) = Weights (Params × BPW / 8 × 1.04)
                + KV-Cache (2 × Layers × KV_Heads × Head_Dim × KV_Bytes × Context / 1024³)
                + Runtime Buffer (~0.95 GB)
```

Single-user LLM decode speed is primarily **memory-bandwidth bound** (`GB/s`), so an RTX 5090 (1,792 GB/s) generates tokens substantially faster than a 448 GB/s card whenever weights fit fully in VRAM.

## Quick Start

```bash
python vram_calc.py
python vram_calc.py --model deepseek-r1-32b --gpu rtx-5090 --quant Q6_K --ctx 16384
python vram_calc.py --model qwen4-35b-a3b --gpu rtx-4090 --quant Q4_K_M --ctx 8192
python vram_calc.py --params 32.8 --layers 64 --kv-heads 8 --head-dim 128 --gpu rtx-3090
```

## 2026 GPU Quick-Reference

| Hardware | Total VRAM | Usable VRAM | Bandwidth | Best Fit (Q4_K_M) |
|---|---|---|---|---|
| **NVIDIA RTX 5090** | 32 GB | ~31.2 GB | 1,792 GB/s | 32B Q6_K/Q8_0, Qwen4-35B-A3B |
| **NVIDIA RTX 5080** | 16 GB | ~15.5 GB | 960 GB/s | 14B Q8_0, 24B Q4_K_M |
| **NVIDIA RTX 4090** | 24 GB | ~23.4 GB | 1,008 GB/s | DeepSeek-R1 32B, Qwen 3 32B |
| **Dual RTX 3090** | 48 GB | ~46.8 GB | 1,680 GB/s | Llama 3.3 70B, DeepSeek-R1 70B |
| **Mac Studio M4 Max** | 128 GB | ~96.0 GB | 546 GB/s | 109B–120B MoE models |

## Useful Links

- **Live Web Calculator:** [https://vrammeter.com/](https://vrammeter.com/)
- **Head-to-Head GPU Comparisons (24 Matchups):** [https://vrammeter.com/compare/](https://vrammeter.com/compare/)
  - [RTX 5090 vs RTX 4090 for Local LLMs](https://vrammeter.com/compare/rtx-5090-vs-rtx-4090/)
  - [Mac Studio M4 Max vs RTX 5090](https://vrammeter.com/compare/rtx-5090-vs-mac-studio-m4-max-128gb/)
  - [Dual RTX 3090 vs RTX 5090](https://vrammeter.com/compare/rtx-5090-vs-dual-rtx-3090/)
- **Qwen4-35B-A3B VRAM Deep-Dive:** [https://vrammeter.com/guides/qwen4-35b-a3b-vram-and-best-gpu/](https://vrammeter.com/guides/qwen4-35b-a3b-vram-and-best-gpu/)
- **Ready Docker Compose & Modelfile Setup Kit:** [https://vrammeter.com/pro-kit/](https://vrammeter.com/pro-kit/)

## License

MIT License — see [LICENSE](LICENSE).
