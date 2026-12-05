# IBIS-M3 4.61B (Preview)

<p align="center">
  <img src="assets/logo.png" alt="MMigliore Labs IBIS" width="96" />
</p>

**[English](README.md) · [Italiano](README.it.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Português](README.pt.md) · [العربية](README.ar.md)**

Website: https://mmiglioreibis.com  
Hugging Face: https://huggingface.co/MMiglioreLabs/IBIS-M3-4.6B-Preview  
Companion Mini Model: https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview  
Technical Preprint (Zenodo): https://zenodo.org/records/24781510 (DOI: `10.5281/zenodo.24781510`)

I am building IBIS because almost every capable AI model today forces you into the same two choices: pay monthly cloud subscriptions while sending your private files to someone else's server, or buy expensive workstation GPUs. **IBIS-M3 4.61B** is a new local, offline omnimodal language model (`4,607,848,115` unique parameters, ~`1.4B` active per token) written and trained from scratch so it can run on an ordinary consumer laptop with `1-2 GB` of RAM and no GPU.

If you are looking for the smaller smartphone-targeted sibling (`991M` parameters extracted cleanly from this model and already running Phase 2 Looped MoE), see [IBIS-Mini-0.99B-Preview](https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview).

---

## Real Architecture (Verified in Code)

Instead of packing a post-training quantized Transformer, IBIS combines native 1.58-bit ternary weights from token zero, an `O(1)` recurrent Complex Mamba-3 backbone, neuromorphic spiking, associative test-time memory, sparse routed experts, recursive core looping, 3-stage `PsicheAttiva v2` cognitive refinement, and built-in audio/vision/OCR codecs:

```text
Input Tokens (+ Vision/Audio Tokens in unified 168,576 vocab)
   │
   ▼
[1] Engram N-Gram Matrix (6.56M params, 32,768 buckets, dim=64, 0-FLOP, IBENGRM1 SSD-mmap)
   │
   ▼
[2] Prelude: blocks[0..1] (1 pass)
   │
   ▼
[3] Core Blocks: blocks[2..7] (K=1 in Phase 1; looped K=3..4 in Phase 2 -> 22-28 logical layers)
   │   ├─ k=0: standard block pass, recurrent state saved in memory_states[(i, 0)]
   │   └─ k>=1: x_in = x + loop_embed[k]; x = x + tanh(loop_gate[k]) * (block_out - x)
   │              isolated recurrent state saved in memory_states[(i, k)]
   │
   ▼
[4] Coda: blocks[8..9] (1 pass)
   │
   ▼
[5] PsicheAttiva v2 (28.61M params): WisdomBank (256 slots, Top-K cosine + ortho)
   │                                -> MetaCognitiveReasoner (Anchor-Sink CoT)
   │                                -> PersonalityCore (sigmoid-gated alignment vector)
   │   + ThinkingModule (16.80M params) + JEPA LatentPredictor (5.25M params, horizons 1,2,3,4,8)
   │
   ▼
[6] Outputs: Tied LM Head + ToolCallingHead + OCRHead + VisionGeneratorHD + IbisAudioCodec
```

### Inside every hybrid block (`10` physical blocks, `d_model = 1024`)
Each block executes four residual sub-layers in order (`norm` -> compute -> residual):
1. **Complex Mamba-3 MIMO SSM (`70.92M` params, `ssm_dim = 64`, `d_conv = 4`, `expand = 2`):** Replaces quadratic attention KV-caches with a constant `O(1)` recurrent state designed to scale across long contexts without memory blowup.
2. **Associative Titans TTT `MemoryCore` (`34.10M` params, `256` slots, `key_dim = 128`):** Differentiable surprise-gated episodic memory inside every block.
3. **Neuromorphic LIF Spiking Dense (`10.52M` params, `tau = 2.0`, `v_threshold = 1.0`):** FastSigmoid spiking gate for bio-inspired sparse activation.
4. **Sparse Ternary BitNet b1.58 MoE + LIF-Expert Gate + Prefetch (`4.14B` params across `32` experts, `top-8` active, `990` BitLinear layers, `qlam = 1.00`):** Only ~`1.4B` parameters activate per token, paired with `LIFNeuronGate` inside experts so only firing neurons compute and an `Expert Prefetch Head` (`~80-83%` prediction hit rate) for NVMe SSD streaming in `1-3 GB` RAM.

### Post-Backbone Cognitive, Omnimodal & Native C++ Stack
- **`PsicheAttiva v2` (`28.61M`):** Combines `WisdomBank` (`Top-K` cosine slot retrieval + orthogonality diversity loss `ortho`), `MetaCognitiveReasoner` (Anchor-Sink CoT refinement), and `PersonalityCore`, paired with `ThinkingModule` (`16.80M`) and the multi-horizon `LatentPredictor` (`JEPA`, `5.25M`).
- **Proprietary `IbisAudioCodec` (`24 kHz`, `12.5 Hz` frame rate, 8-level Split RVQ):** Written natively in PyTorch with zero external codec dependencies, occupying `16,384` audio tokens (`152,159..168,542`) inside the unified `168,576` vocabulary.
- **Vision (`14.62M`), OCR & `VisionGeneratorHeadHD` (`30.95M`):** Encodes `224x224` images (`257` visual tokens) for OCR/multimodal reasoning and decodes `512x512` RGB images from `256` latent tokens.
- **Native `ibis.cpp` + GGUF Engine:** Compiles directly to native CPU binary, supporting `loop.embed` / `loop.gate` (`--n-loops`), separated `(block, loop)` `BlockState` maps, contiguous `pread` LRU expert caching (`--ram-budget`), external `.engram` mmap (`IBENGRM1`, `int8` rows + `f16` scales), and grammar-constrained output.

---

## How Looped MoE (`Prelude -> Core x K -> Coda`) Works

Adding layers usually multiplies weight file size. IBIS decouples **stored parameter size** (`10` physical blocks, `4.61B` ternary weights, `~1.2-1.5 GB`) from **logical reasoning depth** (`22` logical layers at `K = 3`, or `28` at `K = 4`):

- **Prelude (`blocks[0..1]`, 1 pass)** encodes initial representations, and **Coda (`blocks[8..9]`, 1 pass)** formats final states.
- **Looped Core (`blocks[2..7]`)** executes `K` recursive passes over the middle blocks. Pass `k = 0` matches standard `K = 1` forward execution. Each extra pass `k >= 1` injects `loop_embed[k]` (`x_in = x + loop_embed[k]`) and applies `x = x + tanh(loop_gate[k]) * (x_out - x)`.
- **Zero-Init Invariance:** `loop_embed` and `loop_gate` (`~20-50 KB` total in `bf16/fp32`, never BitLinear-quantized) initialize at exact `0.0`. That guarantees zero degradation when switching Phase 1 -> Phase 2 (`max|logits(K=3) - logits(K=1)| = 0.00e+00`, 5/5 unit tests passing in PyTorch and `ibis.cpp`).
- **Isolated `memory_states[(i, k)]`:** Every `(block_index, loop_index)` pair keeps its own Mamba-3 / Titans recurrent state (`22` keys at `K = 3`), preventing pass `k` from overwriting pass `k - 1`.

---

## Honest Status & the 4 Training Phases toward v1.0

`IBIS-M3 4.61B` is targeted for public v1.0 release at the **end of December 2026** across four deliberate phases:

1. **Phase 1 — Hybrid Base Pre-training (`K = 1`) — LIVE NOW ON 4.61B:** Training on an `RTX PRO 6000 Blackwell (96GB)` (`~10.93B` tokens read as of December 5, 2026, continuing toward `~12.5B+` tokens). Native BitNet (`qlam = 1.00`), multimodal training (`audio`, `vis`, `ocr`, `vgen`), and `LatentPredictor` (`JEPA`) are active; no cosine LR annealing or distillation has run yet, so free-form math/coding (`GSM8K`, `HumanEval`) remain `0.0%` at `K = 1`.
2. **Phase 2 — Looped MoE (`10 -> 22` logical layers, `K = 3..4`) — NEXT FOR 4.61B (ALREADY LIVE ON IBIS-MINI):** Activates Zero-Init recursive looping (`--max-loops 4 --varloop`) on top of Phase 1 weights (`0 MB` weight file growth) to deepen reasoning depth.
3. **Phase 3 — Long-Context Calibration (`8k – 16k+` tokens):** Focuses on multi-file repositories and long documents so `O(1)` Mamba-3 state and Engram remain calibrated across extended sequences.
4. **Phase 4 — Cosine LR Annealing + Knowledge Distillation + Native Export:** LR annealing (`1.5e-5 -> 3e-6`), teacher distillation (`Qwen2.5-Coder-32B`, `Qwen3-VL`, `Minerva-7B` Italian corpora), end-to-end tool/coding/OCR verification, and final ternary GGUF export (`~1.2-1.5 GB`).

---

## Observed checkpoints and benchmarks (Phase 1, `K = 1`)

Measured locally on downloaded Vast.ai checkpoints (raw Phase 1, `K = 1`, `KD = 0.0`, no annealing):

| Checkpoint | Tokens Seen | ARC-Easy | MMLU | GSM8K | HumanEval |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `step 123,751` | `1.82B` | `23.2%` (`500` q) | `21.0%` (`500` q) | `0.0%` (`30` q) | `0.0%` (`30` q) |
| `step 521,001` | `8.38B` | `31.0%` (`200` q) | `21.5%` (`200` q) | — | — |
| `step 557,001` | `9.56B` | `26.0%` (`200` q) | `22.4%` (`250` q) | `0.0%` (`10` q) | `0.0%` (`10` q) |
| `step 573,001` | `10.09B` | `22.5%` (`200` q) | `22.0%` (`250` q) | — | — |

Live remote validation at `step 598,750` (`~10.93B` tokens): `code = 2.2763`, `thinking = 2.8460`, `tool = 3.3850`, `agent = 3.6727`, `media = 3.8599`, `identity = 4.2097`, `it = 4.5984`, `en = 6.0311`.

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
