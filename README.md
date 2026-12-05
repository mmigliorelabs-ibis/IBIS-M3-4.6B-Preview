# IBIS-M3 4.61B (Preview)

<p align="center">
  <img src="assets/logo.png" alt="MMigliore Labs IBIS" width="96" />
</p>

Website: https://mmiglioreibis.com  
Hugging Face: https://huggingface.co/MMiglioreLabs/IBIS-M3-4.6B-Preview  
Companion Mini Model: https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview  
Technical Preprint (Zenodo): https://zenodo.org/records/24781510 (DOI: `10.5281/zenodo.24781510`)

I am building IBIS because almost every capable AI model today forces you into the same two choices: pay monthly cloud subscriptions while sending your private files to someone else's server, or buy expensive workstation GPUs. IBIS is a local, offline language model (LLM) written and trained from scratch so it can run on an ordinary consumer laptop with 1-2 GB of RAM and no GPU.

This repository tracks **IBIS-M3 4.61B**, the main desktop/laptop model (`4,607,848,115` unique parameters, ~`1.4B` active per token). If you are looking for the smaller mobile-targeted sibling (`991M` parameters, Looped MoE), see [IBIS-Mini-0.99B-Preview](https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview).

## Honest status right now (Phase 1 of 4)

The model is still in mid-pretraining (`~10.93B` tokens read as of December 5, 2026 on a single rented RTX PRO 6000 Blackwell). This is an open engineering preview showing the architecture, config, and current raw benchmark numbers ahead of the v1.0 release targeted for late December 2026.

At this stage (`K = 1` single pass, no cosine annealing or knowledge distillation yet), free-form math and coding benchmarks (`GSM8K`, `HumanEval`) are still `0.0%` and factual recall still makes mistakes. Coherent chat, reasoning, and code quality are the focus of Phase 2 (Looped MoE), Phase 3 (long-context calibration), and Phase 4 (cosine annealing plus distillation from `Qwen2.5-Coder-32B` and `Minerva-7B`).

## Architecture overview

Instead of compressing a 16-bit Transformer after training, IBIS is trained natively with 1.58-bit ternary weights from token zero and replaces standard attention KV-caches with a constant-memory state-space backbone:

- **Native BitNet b1.58 ternary weights (`990` BitLinear layers, `qlam = 1.00`):** Weights live in `{-1, 0, +1}`. That shrinks a 4.6B model from `~9.2 GB` (`bf16`) down to `~1.2-1.5 GB`, and turns most matrix multiplications into additions on CPU.
- **Complex Mamba-3 SSM (`70.92M` params):** Keeps recurrent state memory `O(1)` regardless of sequence length, avoiding KV-cache memory spikes on long inputs.
- **Sparse MoE with Expert Prefetch (`32` experts, `top-8` active):** `4.14B` parameters sit inside routed experts while only ~`1.4B` parameters are active per token. A lightweight prefetch head predicts upcoming experts at `~80-83%` accuracy so weights can stream from NVMe SSD.
- **Looped MoE (`10` physical blocks -> `22-28` logical layers):** Core blocks `[2..7]` can loop `K = 3` or `4` times at inference/Phase 2 without increasing weight file size (`0 MB` overhead). Pre-training zero-init invariance (`max|logits(K=3) - logits(K=1)| = 0.00e+00`) passes 5/5 unit checks in both PyTorch and `ibis.cpp`.
- **Engram N-gram table (`6.56M` params) + Titans TTT MemoryCore (`34.10M` params):** Constant-time lexical lookup with SSD mmap support paired with surprise-gated episodic memory.
- **PsicheAttiva v2 (`28.61M`), Thinking (`16.80M`), and Multimodal Heads:** Dynamic `<think>` reasoning depth, native tool head, `vision_encoder` (`14.62M`), OCR head, `vision_generator` (`30.95M`), and a custom `24 kHz` 8-level Split RVQ audio codec (`IbisAudioCodec`, `16,384` audio tokens in the shared `168,576` vocabulary).

## Observed checkpoints and benchmarks

Measured locally on downloaded Vast.ai checkpoints (raw Phase 1, `K = 1`, `KD = 0.0`, no annealing):

| Checkpoint | Tokens Seen | ARC-Easy | MMLU | GSM8K | HumanEval |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `step 123,751` | `1.82B` | `23.2%` (`500` q) | `21.0%` (`500` q) | `0.0%` (`30` q) | `0.0%` (`30` q) |
| `step 521,001` | `8.38B` | `31.0%` (`200` q) | `21.5%` (`200` q) | — | — |
| `step 557,001` | `9.56B` | `26.0%` (`200` q) | `22.4%` (`250` q) | `0.0%` (`10` q) | `0.0%` (`10` q) |
| `step 573,001` | `10.09B` | `22.5%` (`200` q) | `22.0%` (`250` q) | — | — |

Live remote validation at `step 598,750` (`~10.93B` tokens): `code = 2.2763`, `thinking = 2.8460`, `tool = 3.3850`, `agent = 3.6727`, `media = 3.8599`, `identity = 4.2097`, `it = 4.5984`, `en = 6.0311`.

## Road to v1.0

1. **Phase 1 (Active):** Base hybrid pre-training (`K = 1`, `RTX PRO 6000 WS`).
2. **Phase 2:** Enable `Looped MoE` (`10 -> 22` logical layers, zero-disruption init).
3. **Phase 3:** Long-context calibration (`8k-16k+` tokens) for Mamba-3 and Engram.
4. **Phase 4:** Cosine LR annealing + Knowledge Distillation (`Qwen2.5-Coder-32B`, `Minerva-7B`) + clean instruction tuning and public GGUF/ternary export.

## Project links and contact

- Author: Fortunato Milko Migliore (`info@mmiglioreibis.com`) — Germany & Sicily, Italy
- Support GPU hours (self-funded, no VC): https://mmiglioreibis.com/supporta.html
- Future v1.0 business license interest: https://mmiglioreibis.com/servizi.html
- License: `CC-BY-NC-SA-4.0` (see `LICENSE.txt`)

```bibtex
@misc{migliore2026ibism3,
  title  = {IBIS-M3: A 4.61B Native Ternary Sparse MoE Omnimodal Architecture for 1-2GB RAM Edge Streaming},
  author = {Fortunato Milko Migliore},
  year   = {2026},
  doi    = {10.5281/zenodo.24781510},
  url    = {https://zenodo.org/records/24781510},
  howpublished = {\url{https://github.com/mmigliorelabs-ibis/IBIS-M3-4.6B-Preview}},
  note   = {MMigliore Labs, https://mmiglioreibis.com (Concept DOI: 10.5281/zenodo.23451190)}
}
```
