# IBIS-M3 4.61B (Preview)

<p align="center">
  <img src="assets/logo.png" alt="MMigliore Labs IBIS" width="96" />
</p>

**[English](README.md) · [Italiano](README.it.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Português](README.pt.md) · [العربية](README.ar.md)**

Sito web: https://mmiglioreibis.com  
Hugging Face: https://huggingface.co/MMiglioreLabs/IBIS-M3-4.6B-Preview  
Modello compagno Mini: https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview  
Preprint tecnico (Zenodo): https://zenodo.org/records/24781510 (DOI: `10.5281/zenodo.24781510`)

Sto costruendo IBIS perché oggi quasi ogni modello AI potente ti obbliga a scegliere tra pagare abbonamenti cloud inviando file privati su server di terzi o acquistare GPU workstation costose. **IBIS-M3 4.61B** è una nuova Intelligenza Artificiale Locale (LLM) omnimodale (`4,607,848,115` parametri unici, ~`1.4B` attivi per token) scritta e addestrata da zero per girare su un normale portatile con `1-2 GB` di RAM e nessuna GPU.

Se cerchi il fratello compatto pensato per smartphone ed edge (`991M` parametri estratti da questo modello e già in Fase 2 Looped MoE), vedi [IBIS-Mini-0.99B-Preview](https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview).

---

## Architettura Reale (verificata dal codice)

Invece di quantizzare a posteriori un Transformer standard, IBIS combina pesi ternari nativi 1.58-bit dal token zero, backbone ricorrente Complex Mamba-3 `O(1)`, spiking neuromorfico, memoria associativa test-time, esperti MoE sparsi, looping ricorsivo nel core, raffinamento cognitivo a 3 stadi `PsicheAttiva v2` e codec audio/visione/OCR integrati:

```text
Input Token (+ Token Visione/Audio nel vocabolario unico da 168,576)
   │
   ▼
[1] Matrice Engram N-Gram (6.56M param, 32,768 bucket, dim=64, 0-FLOP, IBENGRM1 SSD-mmap)
   │
   ▼
[2] Prelude: blocks[0..1] (1 passaggio)
   │
   ▼
[3] Core Blocks: blocks[2..7] (K=1 in Fase 1; ciclati K=3..4 in Fase 2 -> 22-28 layer logici)
   │   ├─ k=0: passaggio standard, stato salvato in memory_states[(i, 0)]
   │   └─ k>=1: x_in = x + loop_embed[k]; x = x + tanh(loop_gate[k]) * (block_out - x)
   │              stato ricorrente isolato salvato in memory_states[(i, k)]
   │
   ▼
[4] Coda: blocks[8..9] (1 passaggio)
   │
   ▼
[5] PsicheAttiva v2 (28.61M param): WisdomBank (256 slot, Top-K coseno + ortho)
   │                                -> MetaCognitiveReasoner (Anchor-Sink CoT)
   │                                -> PersonalityCore (vettore di allineamento sigmoide)
   │   + ThinkingModule (16.80M param) + JEPA LatentPredictor (5.25M param, orizzonti 1,2,3,4,8)
   │
   ▼
[6] Output: LM Head legata + ToolCallingHead + OCRHead + VisionGeneratorHD + IbisAudioCodec
```

### Dentro ogni blocco ibrido (`10` blocchi fisici, `d_model = 1024`)
Ogni blocco esegue quattro sotto-layer residuali in sequenza (`norm` -> calcolo -> residuo):
1. **Complex Mamba-3 MIMO SSM (`70.92M` param, `ssm_dim = 64`, `d_conv = 4`, `expand = 2`):** stato ricorrente costante `O(1)` al posto delle KV-cache quadratiche.
2. **Titans TTT `MemoryCore` associativa (`34.10M` param, `256` slot, `key_dim = 128`):** memoria episodica differenziabile attivata dalla sorpresa in ogni blocco.
3. **LIF Spiking neuromorfico (`10.52M` param, `tau = 2.0`, `v_threshold = 1.0`):** gate a spike FastSigmoid per attivazione sparsa bio-ispirata.
4. **Sparse MoE ternario BitNet b1.58 + LIF-Expert Gate + Prefetch (`4.14B` param su `32` esperti, `top-8` attivi, `990` layer BitLinear, `qlam = 1.00`):** solo ~`1.4B` parametri attivi/token, `LIFNeuronGate` per-neurone e `Expert Prefetch Head` (~`80-83%` hit) per streaming da SSD NVMe in `1-3 GB` di RAM.

### Stack cognitivo, omnimodale e motore C++ nativo
- **`PsicheAttiva v2` (`28.61M`):** `WisdomBank` (Top-K coseno + `ortho`), `MetaCognitiveReasoner` (Anchor-Sink CoT) e `PersonalityCore`, con `ThinkingModule` (`16.80M`) e `LatentPredictor` (`JEPA`, `5.25M`).
- **`IbisAudioCodec` proprietario (`24 kHz`, `12.5 Hz` frame rate, Split RVQ 8 livelli):** PyTorch nativo zero dipendenze esterne (`16,384` token audio nel vocabolario `168,576`).
- **Visione (`14.62M`), OCR & `VisionGeneratorHeadHD` (`30.95M`):** immagini `224x224` (`257` token visivi) e decodifica RGB `512x512` da `256` token latenti.
- **Motore nativo `ibis.cpp` + GGUF:** binario C++ con `--n-loops`, `BlockState` isolato per `(blocco, loop)`, cache LRU `pread` (`--ram-budget`), `.engram` mmap (`IBENGRM1`) e grammar decoding.

---

## Come funziona il Looped MoE (`Prelude -> Core x K -> Coda`)

IBIS separa la **dimensione fisica salvata** (`10` blocchi, `4.61B` pesi ternari, `~1.2-1.5 GB`) dalla **profondità logica di calcolo** (`22` layer logici a `K = 3`, `28` a `K = 4`):

- **`Prelude` (`blocks[0..1]`, 1 passaggio)** e **`Coda` (`blocks[8..9]`, 1 passaggio)** racchiudono **`Looped Core` (`blocks[2..7]`)** ripetuto `K` volte. Il giro `k = 0` è identico a `K = 1`; nei giri `k >= 1` si applicano `x_in = x + loop_embed[k]` e `x = x + tanh(loop_gate[k]) * (x_out - x)`.
- **`loop_embed` e `loop_gate` (`~20-50 KB` in `bf16/fp32`, mai quantizzati BitLinear) partono esattamente a `0.0`:** invarianza matematica garantita (`max|logits(K=3) - logits(K=1)| = 0.00e+00`, 5/5 test in PyTorch e `ibis.cpp`), con chiavi separate `memory_states[(i, k)]` per non sovrascrivere gli stati ricorrenti tra i giri.

---

## Stato reale e le 4 Fasi verso la v1.0 (fine dicembre 2026)

1. **Fase 1 — Pre-training Ibrido (`K = 1`) — ATTIVA ORA SUL 4.61B:** su `RTX PRO 6000 Blackwell (96GB)` (`~10.93B` token letti al 5 dicembre 2026, verso `~12.5B+` token). BitNet nativo (`qlam = 1.00`), multimodalità (`audio`, `vis`, `ocr`, `vgen`) e `LatentPredictor` (`JEPA`) attivi; nessuna annealing LR o distillazione ancora eseguita, quindi `GSM8K`/`HumanEval` restano `0.0%` a `K = 1`.
2. **Fase 2 — Looped MoE (`10 -> 22` layer logici, `K = 3..4`) — PROSSIMA SUL 4.61B (GIÀ LIVE SU IBIS-MINI):** attivazione looping ricorsivo a invarianza Zero-Init (`--max-loops 4 --varloop`, `+0 MB` peso).
3. **Fase 3 — Calibrazione Long-Context (`8k – 16k+` token):** repository multi-file e documenti estesi.
4. **Fase 4 — Cosine LR Annealing + Distillazione Maestri + Export Nativo:** LR `1.5e-5 -> 3e-6`, distillazione da `Qwen2.5-Coder-32B`, `Qwen3-VL` e `Minerva-7B`, test end-to-end e export GGUF ternario (`~1.2-1.5 GB`).

---

## Checkpoint e benchmark osservati (Fase 1, `K = 1`)

| Checkpoint | Token Letti | ARC-Easy | MMLU | GSM8K | HumanEval |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `step 123,751` | `1.82B` | `23.2%` (`500` q) | `21.0%` (`500` q) | `0.0%` (`30` q) | `0.0%` (`30` q) |
| `step 521,001` | `8.38B` | `31.0%` (`200` q) | `21.5%` (`200` q) | — | — |
| `step 557,001` | `9.56B` | `26.0%` (`200` q) | `22.4%` (`250` q) | `0.0%` (`10` q) | `0.0%` (`10` q) |
| `step 573,001` | `10.09B` | `22.5%` (`200` q) | `22.0%` (`250` q) | — | — |

Validazione live remota a `step 598,750` (`~10.93B` token): `code = 2.2763`, `thinking = 2.8460`, `tool = 3.3850`, `agent = 3.6727`, `media = 3.8599`, `identity = 4.2097`, `it = 4.5984`, `en = 6.0311`.

## Link e contatti

- Autore: Fortunato Milko Migliore (`info@mmiglioreibis.com`) — Germania & Sicilia, Italia
- Supporta ore GPU (autofinanziato, zero VC): https://mmiglioreibis.com/supporta.html
- Interesse licenze aziendali future v1.0: https://mmiglioreibis.com/servizi.html
- Licenza: `CC-BY-NC-SA-4.0` (`LICENSE.txt`)
