<div align="center">
  <img src="assets/logo.png" alt="MMigliore Labs · IBIS-M3" width="110" />
  <h1>IBIS-M3 · 4.61B Ternary MoE Omnimodal (Preview)</h1>
  <p><strong>Native BitNet b1.58 Ternary · 32-Expert Sparse MoE (top-8) · Complex Mamba-3 SSM · Engram · ~1.2–1.5 GB Offline</strong></p>
  <p>
    <a href="https://huggingface.co/MMiglioreLabs/IBIS-M3-4.6B-Preview"><img src="https://img.shields.io/badge/Hugging_Face-IBIS--M3--4.6B--Preview-ffcc00?style=for-the-badge" alt="Hugging Face" /></a>
    <a href="https://mmiglioreibis.com/"><img src="https://img.shields.io/badge/Website-mmiglioreibis.com-0ea5e9?style=for-the-badge" alt="Website" /></a>
    <a href="https://doi.org/10.5281/zenodo.24781510"><img src="https://img.shields.io/badge/Zenodo_DOI-10.5281%2Fzenodo.24781510-1682d4?style=for-the-badge" alt="Zenodo DOI v3.1" /></a>
    <a href="https://mmiglioreibis.com/supporta.html?lang=en"><img src="https://img.shields.io/badge/Fund_GPU_Hours-RTX_PRO_6000-f59e0b?style=for-the-badge" alt="Fund GPU Hours" /></a>
    <a href="https://mmiglioreibis.com/servizi.html?lang=en"><img src="https://img.shields.io/badge/Business_Interest-v1.0_License-22c55e?style=for-the-badge" alt="Future v1.0 Business License Interest" /></a>
    <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/"><img src="https://img.shields.io/badge/License-CC--BY--NC--SA--4.0-6366f1?style=for-the-badge" alt="License" /></a>
  </p>
</div>

---

> ### ⚠️ Honest Research Status (`2026-12-03` — Phase 1 of 4)
> **IBIS-M3 is currently in active pre-training (~9.9B tokens seen on a single RTX PRO 6000 Blackwell).**
> This repository is an **open, transparent research preview** documenting the real architecture, memory footprint (`~1.2–1.5 GB`), `O(1)` Mamba-3 state scaling, and verified Looped MoE zero-disruption invariance (`0.00e+00`) ahead of the **full IBIS-M3 v1.0 release (end of December 2026)**.
>
> **We do not inflate benchmarks:** at ~9.9B tokens in Phase 1 (`K = 1`, `KD = 0.0`, no annealing yet), open reasoning benchmarks (`GSM8K`, `HumanEval`) are still `0.0%`. Full text/coding coherence is targeted in **Phase 2 (Looped MoE 10 → 22 layers) + Phase 4 (Cosine Annealing + KD from Qwen2.5-Coder-32B / Minerva-7B)**.
>
> 📄 **Technical Preprint (PDF, Open Access):** [https://zenodo.org/records/24781510](https://zenodo.org/records/24781510) (`DOI: 10.5281/zenodo.24781510` · Concept DOI: `10.5281/zenodo.23451190`)

---

## 1. Key Architectural Innovations

IBIS-M3 is designed from scratch by independent researcher **Fortunato Milko Migliore** ([MMigliore Labs](https://mmiglioreibis.com/), Germany & Italy) to run **100% offline on ordinary consumer laptops with ~1–2 GB RAM and 0 GPU** via SSD layer-window streaming.

| Specification | Verified Value (`base_VAST.pt` · `config.json`) | Practical Impact |
| :--- | :--- | :--- |
| **Unique Parameters** | **`4,607,848,115` (`4.61B`)** (`+5.25M` JEPA predictor) | High knowledge capacity (`~1.4B` active per token) |
| **Sparse MoE + Prefetch** | **`32` experts, `top-8` active** (`4.137B` MoE params) + **Expert Prefetch Head** (`~80–83%` hit rate) | Fast edge/SSD streaming by predicting next-block experts ahead of time |
| **Native Quantization** | **BitNet b1.58 Ternary `{-1, 0, +1}`** (`990` BitLinear layers, `qlam = 1.00`) | Packs down to **`~1.2–1.5 GB`** vs `~9.2 GB` (`bf16`) for a dense 4.6B Transformer (**~6–7× smaller**) |
| **Recurrent Backbone** | **Complex Mamba-3 SSM** (`70.92M` params · `ssm_dim=64`, `d_conv=4`, `expand=2`) | **`O(1)` memory state** — no KV-cache explosion on long context |
| **Titans TTT MemoryCore** | **Surprise-Gated Associative Memory** (`34.10M` params across 10 blocks) | Differentiable episodic test-time memory per block |
| **Neuromorphic Sparsity** | **LIF Spiking Dense** (`10.52M` params · `tau=2.0`, `v_threshold=1.0`) | Energy-aware sparse spiking activation |
| **Engram Matrix** | **`6.56M` params** (`embed_2gram` + `embed_3gram`, `32,768` buckets, `dim=64`, `conv1d`, `q/k/v/out_proj`) | 0-FLOP N-gram knowledge retrieval with SSD offload |
| **PsicheAttiva v2** | **`28.61M` params** (`reasoner 25.20M`, `wisdom_bank 2.36M` w/ orthogonal diversity `ortho`, `personality 1.05M`) | Post-backbone cognitive refinement + persistent wisdom slots |
| **Thinking Module** | **`16.80M` params** (`mini_reasoner`, `think_depth_predictor`, `think_gate`) | Dynamic `<think>...</think>` reasoning depth control |
| **JEPA Latent Predictor** | **`5.25M` params** (`lat` loss active in training) | Self-supervised latent next-state prediction |
| **Native Tool Calling** | **`tool_head`** (`tool_classifier`, `tool_param_generator`, `param_decoder`) | Native structured agent/tool invocation |
| **Native Audio (STT + TTS)** | **IbisAudioCodec (100% Native Proprietary)** — `24 kHz` mono, `12.5 Hz` latent frames, 8-level Split RVQ (`16,384` audio tokens `152,159..168,542`, zero external dependencies) | Unified bidirectional speech-to-text & text-to-speech integrated directly in IBIS & GGUF |
| **Vision, OCR & Image Gen** | **`vision_encoder`** (`14.62M`) + **`ocr_head`** + **`vision_generator`** (`30.95M` w/ `codebook`, `decoder`, `face_preservation`, `lm_to_visual`) | Image understanding, OCR, and native image generation in one checkpoint |
| **Looped MoE (Phase 2 Ready)** | `2` Prelude + `6 × K` Looped Core + `2` Coda (`10 → 22–28` logical layers) | **Zero-disruption verified:** `max|logits(K=3) - logits(K=1)| = 0.00e+00` (PyTorch `fp32/bf16` & C++ `ibis.cpp`) with **+0 MB** model growth |

> *Note on Looped MoE (`0.00e+00`):* Verified as **architectural zero-init pre-training invariance on logits** (5/5 unit tests in PyTorch & C++ `ibis.cpp`); active Looped MoE training (`10 → 22` logical layers) begins in **Phase 2**.

---

## 2. Transparent Phase 1 Evaluation Snapshot (`eval_results.json`)

All results below were measured locally on the live Vast.ai checkpoint (`base_VAST.pt`, Phase 1 raw pre-training, `K = 1`, `KD = 0.0`, no annealing):

| Evaluation | `step 123,751` (`1.82B` tok) | `step 521,001` (`8.38B` tok) | `step 557,001` (`9.56B` tok) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **ARC-Easy** | `23.2%` (500 q) | **`31.0%`** (200 q) | `26.0%` (200 q) | Rising from baseline |
| **MMLU** | `21.0%` (500 q) | `21.5%` (200 q) | **`22.4%`** (250 q) | Still near random during raw Phase 1 |
| **GSM8K** | `0.0%` (30 q) | — | `0.0%` (10 q) | Awaits Phase 2 Looped MoE + Phase 4 Annealing/KD |
| **HumanEval** | `0.0%` (30 q) | — | `0.0%` (10 q) | Awaits Phase 2 Looped MoE + Phase 4 Annealing/KD |
| **Looped MoE Invariance (`K=3` vs `K=1`)** | — | **`0.00e+00`** | **`0.00e+00`** | Architectural zero-init pre-training invariance on logits (5/5 tests); full Looped MoE training starts Phase 2 |
| **Vision / OCR Loss (train)** | — | `vis ~1.10`, `ocr ~0.26` | **`vis ~0.85`, `ocr ~0.11`** | Multimodal heads converging cleanly |

---

## 3. Roadmap to IBIS-M3 v1.0 (End of December 2026)

Training runs 24/7 on a single **NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`~$1.52/hour` ≈ `€35/day`):

1. **Phase 1 (Active now → ~12.5B tokens):** Hybrid pre-training (`K = 1`, `LR = 1.5e-5`, `text_weight = 0.28`).
2. **Phase 2 (Dec 9–12):** Zero-disruption **Looped MoE** expansion (`10 → 22` logical layers via `--max-loops 4 --varloop`).
3. **Phase 3 (Dec 13–14):** **Long-Context** calibration (`8k–16k+` tokens) for Mamba-3 + Engram.
4. **Phase 4 (Dec 15–19):** **Cosine Annealing (`LR → 3e-6`) + Knowledge Distillation** (`Qwen2.5-Coder-32B-Instruct` & `Minerva-7B`) + full public benchmark suite + **~1.3 GB ternary GGUF v1.0 release**.

---

## 4. Support Independent Research & Future v1.0 Business License

MMigliore Labs is 100% independent — no venture capital, no Big Tech sponsorship.

- ⚡ **Fund Real GPU Hours (`€5 = ~3.5h`, `€35 = 1 full day`):** [https://mmiglioreibis.com/supporta.html](https://mmiglioreibis.com/supporta.html?lang=en)
- 🏢 **Future Commercial License Interest (when v1.0 releases, end of Dec 2026 — no services for sale today):** [https://mmiglioreibis.com/servizi.html](https://mmiglioreibis.com/servizi.html?lang=en)
- 🌐 **Official Website:** [https://mmiglioreibis.com/](https://mmiglioreibis.com/)
- ✉️ **Direct Contact:** `info@mmiglioreibis.com`

---

## 5. License & Citation

Released under **CC-BY-NC-SA-4.0** (see `LICENSE.txt`): free for personal use, research, and non-commercial experimentation/derivatives (must attribute MMigliore Labs and keep the same non-commercial ShareAlike license); commercial use requires a written commercial license from MMigliore Labs.

```bibtex
@misc{migliore2026ibism3,
  title  = {IBIS-M3: A 4.61B Native Ternary Sparse MoE Omnimodal Architecture for 1-2GB RAM Edge Streaming},
  author = {Fortunato Milko Migliore},
  year   = {2026},
  doi    = {10.5281/zenodo.24781510},
  url    = {https://zenodo.org/records/24781510},
  howpublished = {\url{https://huggingface.co/MMiglioreLabs/IBIS-M3-4.6B-Preview}},
  note   = {MMigliore Labs, https://mmiglioreibis.com (Concept DOI: 10.5281/zenodo.23451190)}
}
```
