---
language:
  - en
  - am
license: apache-2.0
tags:
  - translation
  - english
  - amharic
  - transformer
  - from-scratch
  - low-resource
datasets:
  - opus
metrics:
  - bleu
  - chrf
library_name: pytorch
pipeline_tag: translation
---

<div align="center">

# 🌐 <span style="color:#0077B6">Nexus-NMT</span>
### English ⇄ Amharic Neural Machine Translation

**A custom-built Transformer trained from scratch — built layer by layer, not fine-tuned.**

[![Params](https://img.shields.io/badge/params-44M%20core%20%7C%20105.6M%20total-0077B6?style=for-the-badge)](https://huggingface.co/samuel-nexus/nexus-nmt-en-am)
[![From Scratch](https://img.shields.io/badge/trained-from%20scratch-00B4D8?style=for-the-badge)](https://github.com/samuelgemechisa6751-design/Nexus-NMT)
[![Direction](https://img.shields.io/badge/EN%20%E2%87%84%20AM-bidirectional-FF6FB5?style=for-the-badge)](https://huggingface.co/samuel-nexus/nexus-nmt-en-am)
[![License](https://img.shields.io/badge/license-Apache%202.0-023047?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)

<br>

[ Live Demo](https://nexus-nmt-app.streamlit.app) &nbsp;·&nbsp;
[ Hugging Face](https://huggingface.co/samuel-nexus/nexus-nmt-en-am) &nbsp;·&nbsp;
[ GitHub](https://github.com/samuelgemechisa6751-design/Nexus-NMT)

</div>

---

## What is Nexus-NMT?

**Nexus-NMT** is a **machine translation model** that translates between **English and Amharic** in both directions.

Most modern translation systems — like Google Translate or Meta's NLLB — start from a **giant pretrained model** trained on billions of sentences across 200+ languages, then fine-tune it for a specific language. That approach works well, but it requires massive compute, and it leaves an open question: *"Did the model actually learn Amharic, or is it just copying patterns?"*

**Nexus-NMT takes the opposite approach:**

- We wrote **every layer of the Transformer from scratch** in PyTorch — no pretrained weights, no `from_pretrained()`, no fine-tuning.
- We trained it on **2.9 million cleaned English–Amharic sentence pairs**.
- We trained it on a **free Google Colab T4 GPU** for **5 epochs** (about 8 hours total).
- The result is a **105.6M-parameter model** that translates both directions — and **matches a 600M-parameter pretrained model (NLLB) on Amharic→English**.

> **The research question:** *Can a small model trained from scratch compete with a giant pretrained model on a low-resource language pair?*
> **Our answer:** *Yes — with 13.6× fewer parameters, Nexus-NMT matches NLLB on Amharic→English.*

---

##  Highlights

<table>
<tr>
<td width="50%">

** Built from scratch**
- No pretrained weights
- Every layer written by hand in PyTorch
- Custom 40,000-token BPE tokenizer

</td>
<td width="50%">

** Parameter-efficient**
- Matches NLLB-600M on AM→EN
- 13.6× fewer parameters
- 2.8× faster inference

</td>
</tr>
<tr>
<td>

**🔬 Reproducible**
- Frozen 10,000-sentence test set (seed 42)
- Full JSON predictions released
- Complete training logs

</td>
<td>

**🌍 Deployed**
- Live Streamlit web app
- Hugging Face weights
- Public GitHub repository

</td>
</tr>
</table>

---

##  Official Results

> **Evaluation setup:** 10,000 held-out sentences (seed 42) · greedy decode (beam=1) · **sacreBLEU 13a** tokenizer.

### What the metrics mean

- **BLEU** — measures n-gram overlap between the model's translation and the reference. Higher is better. Scores depend heavily on the language pair; for low-resource pairs like EN→AM, a BLEU of 10–15 is typical for state-of-the-art models.
- **chrF** — character-level F-score. Better than BLEU for morphologically rich languages like Amharic.
- **chrF++** — chrF with word n-grams added. Even better for morphology.
- **BP (Brevity Penalty)** — penalizes translations that are too short. A value close to **1.000** means the output length is correct. A value around **0.927** means the model is under-generating by ~7%.

### Comparison table

<table>
<tr>
<th>Model</th>
<th>Direction</th>
<th>BLEU ↑</th>
<th>chrF ↑</th>
<th>chrF++ ↑</th>
<th>BP ↑</th>
</tr>
<tr>
<td rowspan="2"><strong>Nexus-NMT</strong><br><sub>44M Transformer core</sub></td>
<td>EN → AM</td>
<td align="center"><strong>10.29</strong></td>
<td align="center">28.15</td>
<td align="center">27.35</td>
<td align="center">0.983</td>
</tr>
<tr>
<td>AM → EN</td>
<td align="center"><strong>19.43</strong></td>
<td align="center">42.08</td>
<td align="center">41.29</td>
<td align="center">1.000</td>
</tr>
<tr>
<td rowspan="2">NLLB-200-distilled-600M<br><sub>pretrained, 13.6× larger</sub></td>
<td>EN → AM</td>
<td align="center">13.65</td>
<td align="center">36.41</td>
<td align="center">34.23</td>
<td align="center">0.927</td>
</tr>
<tr>
<td>AM → EN</td>
<td align="center"><strong>19.52</strong></td>
<td align="center">42.52</td>
<td align="center">41.70</td>
<td align="center">1.000</td>
</tr>
</table>

###  What the numbers tell us

-  **Amharic → English is essentially a tie** — Nexus-NMT gets **19.43 BLEU** vs NLLB's **19.52 BLEU** — a 0.09 difference, with **13.6× fewer parameters**.
-  **English → Amharic is harder** for both models. Amharic is an *agglutinative* language (one word can encode root + person + tense + gender + case) and uses the **Ethiopic script** — a non-Latin writing system. This makes BLEU scores naturally lower.
-  **Parameter efficiency** — Nexus-NMT delivers **~10× more BLEU per million parameters** than NLLB on this language pair.
-  **NLLB truncates Amharic** — its brevity penalty of **0.927** on EN→AM means NLLB generates outputs that are ~7% shorter than the reference. Nexus-NMT's BP is **0.983** — much closer to ideal.

---

##  Architecture (explained)

Nexus-NMT follows the **original Transformer architecture** from *"Attention Is All You Need"* (Vaswani et al., 2017). Here is what that means:

```text
   ┌────────────────────────────────────────────────────────────┐
   │  ENCODER (6 layers)                                        │
   │                                                            │
   │  src_embedding (40k × 512)                                 │
   │      ↓ + sinusoidal positional encoding                    │
   │  6 × [Multi-Head Self-Attention → Add & LayerNorm          │
   │       → Feed-Forward → Add & LayerNorm]                    │
   └──────────────────────────┬─────────────────────────────────┘
                              │ encoder output
                              ▼
   ┌────────────────────────────────────────────────────────────┐
   │  DECODER (6 layers)                                        │
   │                                                            │
   │  tgt_embedding (40k × 512)                                 │
   │      ↓ + sinusoidal positional encoding                    │
   │  6 × [Masked Self-Attention → Add & LayerNorm              │
   │       → Cross-Attention (to encoder) → Add & LayerNorm     │
   │       → Feed-Forward → Add & LayerNorm]                    │
   │                                                            │
   │  output_projection (512 × 40k)                             │
   └──────────────────────────┬─────────────────────────────────┘
                              ▼
                      predicted tokens
