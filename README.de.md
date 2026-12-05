# IBIS-M3 4.61B (Preview)

<p align="center">
  <img src="assets/logo.png" alt="MMigliore Labs IBIS" width="96" />
</p>

**[English](README.md) · [Italiano](README.it.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Português](README.pt.md) · [العربية](README.ar.md)**

Website: https://mmiglioreibis.com  
Hugging Face: https://huggingface.co/MMiglioreLabs/IBIS-M3-4.6B-Preview  
Kompaktes Mini-Modell: https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview  
Technisches Preprint (Zenodo): https://zenodo.org/records/24781510 (DOI: `10.5281/zenodo.24781510`)

Ich entwickle IBIS, weil leistungsfähige KI heute fast immer zwei Zwänge mit sich bringt: Cloud-Abos auf fremden Servern oder teure Workstation-GPUs. **IBIS-M3 4.61B** ist eine neue **Lokale Künstliche Intelligenz (LLM)** (`4,607,848,115` eindeutige Parameter, ~`1.4B` aktiv pro Token), von Grund auf entwickelt für gewöhnliche Laptops mit `1-2 GB` RAM und ohne GPU.

Für das kompakte Smartphone-/Edge-Modell (`991M` Parameter, bereits aktiv in Phase 2 Looped MoE) siehe [IBIS-Mini-0.99B-Preview](https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview).

---

## Reale Architektur (im Code verifiziert)

Statt nachträglicher Quantisierung vereint IBIS natives 1.58-Bit-Ternärtraining ab Token Null, ein `O(1)`-rekurrentes Complex-Mamba-3-Backbone, neuromorphes LIF-Spiking, assoziativen Test-Time-Speicher, Sparse MoE, rekursives Core-Looping, das 3-stufige `PsicheAttiva v2`-Modul sowie eigene Audio-, Vision- und OCR-Codecs:

```text
Eingabe-Tokens (+ Vision/Audio-Tokens im gemeinsamen 168,576-Vokabular)
   │
   ▼
[1] Engram N-Gram Matrix (6.56M Param, 32,768 Buckets, dim=64, 0-FLOP, IBENGRM1 SSD-mmap)
   │
   ▼
[2] Prelude: blocks[0..1] (1 Durchlauf)
   │
   ▼
[3] Core Blocks: blocks[2..7] (K=1 in Phase 1; geloopt K=3..4 in Phase 2 -> 22-28 logische Layer)
   │   ├─ k=0: Standard-Pass, Zustand in memory_states[(i, 0)]
   │   └─ k>=1: x_in = x + loop_embed[k]; x = x + tanh(loop_gate[k]) * (block_out - x)
   │              isolierter Zustand in memory_states[(i, k)]
   │
   ▼
[4] Coda: blocks[8..9] (1 Durchlauf)
   │
   ▼
[5] PsicheAttiva v2 (28.61M Param): WisdomBank (256 Slots, Top-K Kosinus + Ortho)
   │                                -> MetaCognitiveReasoner (Anchor-Sink CoT)
   │                                -> PersonalityCore (Sigmoid-Ausrichtungsvektor)
   │   + ThinkingModule (16.80M Param) + JEPA LatentPredictor (5.25M Param, Horizonte 1,2,3,4,8)
   │
   ▼
[6] Ausgaben: Geteilter LM-Head + ToolCallingHead + OCRHead + VisionGeneratorHD + IbisAudioCodec
```

### Aufbau jedes Hybrid-Blocks (`10` physische Blöcke, `d_model = 1024`)
1. **Complex Mamba-3 MIMO SSM (`70.92M` Param, `ssm_dim = 64`, `d_conv = 4`, `expand = 2`):** konstanter `O(1)`-Zustand statt quadratischer KV-Caches.
2. **Titans TTT `MemoryCore` (`34.10M` Param, `256` Slots, `key_dim = 128`):** überraschungsgesteuerter episodischer Speicher.
3. **Neuromorphes LIF-Spiking (`10.52M` Param, `tau = 2.0`, `v_threshold = 1.0`):** FastSigmoid-Sparsität.
4. **Ternäres Sparse BitNet b1.58 MoE + LIF-Expert-Gate + Prefetch (`4.14B` Param über `32` Experten, `top-8` aktiv, `990` BitLinear-Layer, `qlam = 1.00`):** nur ~`1.4B` aktive Parameter/Token, `LIFNeuronGate` auf Neuronenebene und `Expert Prefetch Head` (`~80-83%` Trefferrate) für NVMe-SSD-Streaming in `1-3 GB` RAM.

### Kognitiver, multimodaler & nativer C++-Stack
- **`PsicheAttiva v2` (`28.61M`):** `WisdomBank`, `MetaCognitiveReasoner` (Anchor-Sink CoT) und `PersonalityCore`, ergänzt durch `ThinkingModule` (`16.80M`) und `LatentPredictor` (`JEPA`, `5.25M`).
- **Proprietärer `IbisAudioCodec` (`24 kHz`, `12.5 Hz`, 8-stufiges Split RVQ):** reines PyTorch ohne externe Codecs (`16,384` Audio-Tokens).
- **Vision (`14.62M`), OCR & `VisionGeneratorHeadHD` (`30.95M`):** `224x224`-Encoder und `512x512`-RGB-Decoder.
- **Native `ibis.cpp` + GGUF-Engine:** `--n-loops`, isolierte `(Block, Loop)`-`BlockState`-Zustände, `pread`-LRU-Cache (`--ram-budget`), `.engram`-mmap (`IBENGRM1`) und Grammar-Constrained-Decoding.

---

## Wie Looped MoE (`Prelude -> Core x K -> Coda`) funktioniert

IBIS trennt **gespeicherte Modellgröße** (`10` Blöcke, `4.61B` ternäre Parameter, `~1.2-1.5 GB`) von **logischer Denktiefe** (`22` logische Layer bei `K = 3`, bis zu `28` bei `K = 4`):

- `Prelude` (`blocks[0..1]`) und `Coda` (`blocks[8..9]`) umschließen den geloopten Kern (`blocks[2..7]` × `K`). Ab `k >= 1` greift `x_in = x + loop_embed[k]` mit **Zero-Init Residual Gate** `x = x + tanh(loop_gate[k]) * (x_out - x)`.
- Da `loop_embed` und `loop_gate` (`~20-50 KB` in `bf16/fp32`, nicht ternär) bei exakt `0.0` starten, gilt beim Start exakte Invarianz (`max|logits(K=3) - logits(K=1)| = 0.00e+00`, 5/5 Tests in PyTorch und `ibis.cpp`), während `memory_states[(i, k)]` alle Zustände sauber je Iteration isoliert.

---

## Status & alle 4 Phasen bis v1.0 (Ende Dezember 2026)

1. **Phase 1 — Hybrides Pre-Training (`K = 1`) — LIVE AUF 4.61B:** läuft auf `RTX PRO 6000 Blackwell (96GB)` (`~10.93B` Tokens am 5. Dezember 2026, Ziel `~12.5B+`). Noch ohne LR-Annealing/Destillation (`GSM8K`/`HumanEval` bei `0.0%`).
2. **Phase 2 — Looped MoE (`10 -> 22` logische Layer, `K = 3..4`) — ALS NÄCHSTES AUF 4.61B (LIVE AUF IBIS-MINI):** Zero-Init-Looping mit `0 MB` Dateizuwasch.
3. **Phase 3 — Long-Context (`8k – 16k+` Tokens):** Kalibrierung von Mamba-3 `O(1)` und Engram.
4. **Phase 4 — Cosine LR Annealing + Lehrer-Destillation + Export:** `Qwen2.5-Coder-32B`, `Qwen3-VL`, `Minerva-7B` und ternärer GGUF-Export (`~1.2-1.5 GB`).

---

## Gemessene Checkpoints & Benchmarks (Phase 1, `K = 1`)

| Checkpoint | Tokens | ARC-Easy | MMLU | GSM8K | HumanEval |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `step 123,751` | `1.82B` | `23.2%` (`500` q) | `21.0%` (`500` q) | `0.0%` (`30` q) | `0.0%` (`30` q) |
| `step 521,001` | `8.38B` | `31.0%` (`200` q) | `21.5%` (`200` q) | — | — |
| `step 557,001` | `9.56B` | `26.0%` (`200` q) | `22.4%` (`250` q) | `0.0%` (`10` q) | `0.0%` (`10` q) |
| `step 573,001` | `10.09B` | `22.5%` (`200` q) | `22.0%` (`250` q) | — | — |

Remote `[VAL]` bei `step 598,750` (`~10.93B` Tokens): `code = 2.2763`, `thinking = 2.8460`, `tool = 3.3850`, `agent = 3.6727`, `media = 3.8599`, `identity = 4.2097`, `it = 4.5984`, `en = 6.0311`.

## Links & Kontakt

- Autor: Fortunato Milko Migliore (`info@mmiglioreibis.com`) — Deutschland & Sizilien, Italien
- GPU-Stunden fördern (eigenfinanziert): https://mmiglioreibis.com/supporta.html
- Künftige Business-Lizenzen v1.0: https://mmiglioreibis.com/servizi.html
- Lizenz: `CC-BY-NC-SA-4.0` (`LICENSE.txt`)
