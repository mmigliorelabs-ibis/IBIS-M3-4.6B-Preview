# IBIS-M3 4.61B (Preview)

<p align="center">
  <img src="assets/logo.png" alt="MMigliore Labs IBIS" width="96" />
</p>

**[English](README.md) · [Italiano](README.it.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Português](README.pt.md) · [العربية](README.ar.md)**

Site web : https://mmiglioreibis.com  
Hugging Face : https://huggingface.co/MMiglioreLabs/IBIS-M3-4.6B-Preview  
Modèle compagnon Mini : https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview  
Prépublication technique (Zenodo) : https://zenodo.org/records/24781510 (DOI : `10.5281/zenodo.24781510`)

Je développe IBIS pour offrir une alternative locale aux abonnements cloud et aux GPU coûteux. **IBIS-M3 4.61B** est une nouvelle Intelligence Artificielle Locale (LLM) omnimodale (`4,607,848,115` paramètres uniques, ~`1.4B` actifs/token) conçue de zéro pour tourner sur un ordinateur portable ordinaire avec `1-2 Go` de RAM et sans GPU. Voir aussi sa version mobile : [IBIS-Mini-0.99B-Preview](https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview).

---

## Architecture Réelle (vérifiée dans le code)

```text
Tokens (+ Vision/Audio dans le vocabulaire unifié 168,576)
   ▼
[1] Engram N-Gram (6.56M params, 32,768 buckets, dim=64, 0-FLOP, IBENGRM1 SSD-mmap)
   ▼
[2] Prelude : blocks[0..1] (1 passe) -> [3] Looped Core : blocks[2..7] (K=1 Phase 1; K=3..4 Phase 2 -> 22-28 couches) -> [4] Coda : blocks[8..9]
   ▼
[5] PsicheAttiva v2 (28.61M : WisdomBank 256 slots + MetaCognitiveReasoner + PersonalityCore)
    + ThinkingModule (16.80M) + JEPA LatentPredictor (5.25M)
   ▼
[6] Sorties : Tied LM Head + ToolCallingHead + OCRHead + VisionGeneratorHD + IbisAudioCodec
```

- **Dans chaque bloc (`10` physiques, `d_model = 1024`) :** `Mamba3ComplexSSM` `O(1)` (`70.92M`), `Titans TTT MemoryCore` (`34.10M`), `LIF Spiking` (`10.52M`) et `SparseMoELayer` ternaire BitNet b1.58 (`32` experts, `top-8`, `990` couches BitLinear, `qlam = 1.00`, `LIFNeuronGate` + `Expert Prefetch Head` `~80-83%` pour streaming SSD).
- **Omnimodal et C++ natif :** `IbisAudioCodec` (`24 kHz`, Split RVQ 8 niveaux), `VisionEncoder` (`14.62M`), `VisionGeneratorHeadHD` (`30.95M`) et `ibis.cpp` avec `--n-loops`, `BlockState` isolé par `(bloc, boucle)`, cache LRU `pread` (`--ram-budget`) et `.engram` mmap (`IBENGRM1`).
- **Looped MoE :** pour `k >= 1`, `x_in = x + loop_embed[k]` et `x = x + tanh(loop_gate[k]) * (x_out - x)` initialisés à `0.0` exact (`max|logits(K=3)-logits(K=1)| = 0.00e+00`, 5/5 tests) avec états isolés `memory_states[(i, k)]`.

## Statut & les 4 Phases vers la v1.0 (fin décembre 2026)

1. **Phase 1 (`K = 1`) — EN COURS SUR 4.61B :** `RTX PRO 6000 Blackwell` (`~10.93B` tokens lus, vers `~12.5B+`); sans annealing/distillation encore (`GSM8K`/`HumanEval` `0.0%`).
2. **Phase 2 — Looped MoE (`10 -> 22` couches logiques, `+0 Mo`) — PROCHAINE ÉTAPE 4.61B (DÉJÀ ACTIVE SUR MINI).**
3. **Phase 3 — Calibration Long-Context (`8k–16k+` tokens).**
4. **Phase 4 — Cosine Annealing + Distillation (`Qwen2.5-Coder-32B`, `Qwen3-VL`, `Minerva-7B`) + GGUF ternaire (`~1.2-1.5 Go`).**

## Benchmarks observés (Phase 1, `K = 1`)

- `step 123,751` (`1.82B` tok) : ARC-Easy `23.2%`, MMLU `21.0%`, GSM8K `0.0%`, HumanEval `0.0%`
- `step 521,001` (`8.38B` tok) : ARC-Easy `31.0%`, MMLU `21.5%`
- `step 557,001` (`9.56B` tok) : ARC-Easy `26.0%`, MMLU `22.4%`, GSM8K `0.0%`, HumanEval `0.0%`
- `step 573,001` (`10.09B` tok) : ARC-Easy `22.5%`, MMLU `22.0%`
- Validation `[VAL]` à `step 598,750` (`~10.93B` tok) : `code 2.2763`, `thinking 2.8460`, `tool 3.3850`, `agent 3.6727`, `media 3.8599`, `identity 4.2097`, `it 4.5984`, `en 6.0311`.

Auteur : Fortunato Milko Migliore (`info@mmiglioreibis.com`) · GPU : https://mmiglioreibis.com/supporta.html · Licences v1.0 : https://mmiglioreibis.com/servizi.html · `CC-BY-NC-SA-4.0`
