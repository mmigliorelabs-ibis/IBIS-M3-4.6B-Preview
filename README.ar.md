# IBIS-M3 4.61B (Preview)

<p align="center">
  <img src="assets/logo.png" alt="MMigliore Labs IBIS" width="96" />
</p>

**[English](README.md) · [Italiano](README.it.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Français](README.fr.md) · [Português](README.pt.md) · [العربية](README.ar.md)**

الموقع الرسمي: https://mmiglioreibis.com  
Hugging Face: https://huggingface.co/MMiglioreLabs/IBIS-M3-4.6B-Preview  
النموذج الشقيق المصغر: https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview  
الورقة العلمية الأولية (Zenodo): https://zenodo.org/records/24781510 (DOI: `10.5281/zenodo.24781510`)

أبني IBIS لتقديم بديل محلي حر عن الاشتراكات السحابية وبطاقات GPU المكلفة. **IBIS-M3 4.61B** هو نموذج **ذكاء اصطناعي محلي جديد (LLM)** متعدد الوسائط (`4,607,848,115` معاملًا فريدًا، ~`1.4B` نشط لكل توكن) صُمم ودُرّب من الصفر ليعمل على حاسوب محمول عادي بذاكرة `1-2 GB` دون GPU. للاطلاع على النسخة المدمجة للهواتف انظر [IBIS-Mini-0.99B-Preview](https://github.com/mmigliorelabs-ibis/IBIS-Mini-0.99B-Preview).

---

## البنية الحقيقية (متحقق منها في الكود)

```text
الرموز (+ الرؤية/الصوت في مفردات موحدة 168,576)
   ▼
[1] Engram N-Gram (6.56M معامل، 32,768 حاوية، dim=64، 0-FLOP، IBENGRM1 SSD-mmap)
   ▼
[2] Prelude: blocks[0..1] (تمريرة 1) -> [3] Looped Core: blocks[2..7] (K=1 مرحلة 1؛ K=3..4 مرحلة 2 -> 22-28 طبقة) -> [4] Coda: blocks[8..9]
   ▼
[5] PsicheAttiva v2 (28.61M: WisdomBank 256 خانة + MetaCognitiveReasoner + PersonalityCore)
    + ThinkingModule (16.80M) + JEPA LatentPredictor (5.25M)
   ▼
[6] المخرجات: LM Head + ToolCallingHead + OCRHead + VisionGeneratorHD + IbisAudioCodec
```

- **داخل كل كتلة (`10` فيزيائية، `d_model = 1024`):** `Mamba3ComplexSSM` بذاكرة `O(1)` (`70.92M`)، `Titans TTT MemoryCore` (`34.10M`)، `LIF Spiking` (`10.52M`)، و `SparseMoELayer` ثلاثي BitNet b1.58 (`32` خبيرًا، `top-8`، `990` طبقة BitLinear، `qlam = 1.00`، `LIFNeuronGate` و `Expert Prefetch Head` `~80-83%` للبث من SSD).
- **الوسائط المتعددة ومحرك C++:** `IbisAudioCodec` (`24 kHz`، Split RVQ بـ 8 مستويات)، `VisionEncoder` (`14.62M`)، `VisionGeneratorHeadHD` (`30.95M`)، و `ibis.cpp` مع `--n-loops` و `BlockState` معزول لكل `(كتلة، حلقة)` وذاكرة LRU `pread` (`--ram-budget`) و `.engram` mmap (`IBENGRM1`).
- **Looped MoE:** في `k >= 1` يُطبق `x_in = x + loop_embed[k]` و `x = x + tanh(loop_gate[k]) * (x_out - x)` بدءًا من الصفر (`max|logits(K=3)-logits(K=1)| = 0.00e+00`، 5/5 اختبارات) مع عزل `memory_states[(i, k)]`.

## الحالة والمراحل الأربع نحو v1.0 (نهاية ديسمبر 2026)

1. **المرحلة 1 (`K = 1`) — نشطة الآن على 4.61B:** على `RTX PRO 6000 Blackwell` (`~10.93B` توكن، نحو `~12.5B+`)؛ دون تلدين/تقطير بعد (`GSM8K`/`HumanEval` `0.0%`).
2. **المرحلة 2 — Looped MoE (`10 -> 22` طبقة منطقية، `+0 MB`) — التالية لـ 4.61B (نشطة بالفعل على MINI).**
3. **المرحلة 3 — معايرة السياق الطويل (`8k–16k+` توكن).**
4. **المرحلة 4 — Cosine Annealing + التقطير (`Qwen2.5-Coder-32B`, `Qwen3-VL`, `Minerva-7B`) + GGUF ثلاثي (`~1.2-1.5 GB`).**

## نتائج التحقق (المرحلة 1، `K = 1`)

- `step 123,751` (`1.82B` توكن): ARC-Easy `23.2%`, MMLU `21.0%`, GSM8K `0.0%`, HumanEval `0.0%`
- `step 521,001` (`8.38B` توكن): ARC-Easy `31.0%`, MMLU `21.5%`
- `step 557,001` (`9.56B` توكن): ARC-Easy `26.0%`, MMLU `22.4%`, GSM8K `0.0%`, HumanEval `0.0%`
- `step 573,001` (`10.09B` توكن): ARC-Easy `22.5%`, MMLU `22.0%`
- التحقق البعيد `[VAL]` عند `step 598,750` (`~10.93B` توكن): `code 2.2763`, `thinking 2.8460`, `tool 3.3850`, `agent 3.6727`, `media 3.8599`, `identity 4.2097`, `it 4.5984`, `en 6.0311`.

المؤلف: Fortunato Milko Migliore (`info@mmiglioreibis.com`) · GPU: https://mmiglioreibis.com/supporta.html · التراخيص v1.0: https://mmiglioreibis.com/servizi.html · `CC-BY-NC-SA-4.0`
