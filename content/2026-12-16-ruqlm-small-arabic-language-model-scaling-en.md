Title: RuqLM: What Scales in a Small Arabic Language Model? Surface Form Saturates, Entity Persistence Scales
Date: 2026-12-16
Category: AI/ML
Tags: SLM, AI, paper-review
Summary: RuqLM trains five Arabic Transformer LMs (0.74M–29.89M parameters) on a fixed 76.8M-token budget and finds that surface-form quality and lexical diversity saturate at tiny scale while discourse entity persistence scales strongly with capacity — replicating and extending TinyStories to morphologically complex Arabic.

## Why This Paper Matters

The TinyStories result (Eldan & Li, 2023) was striking: English language models with as few as 1 million parameters can generate grammatically fluent stories, suggesting that surface-form language quality is achievable at extremely small scale. But TinyStories used GPT-4 to grade stories on 1–5 Likert scales, and those scales hit their ceiling even for tiny models.

For Arabic specifically, the question is harder. Arabic has:
- **Clitic attachment:** Prepositions, conjunctions, and pronouns attach to words as clitics, making tokenization and surface generation more complex
- **Gender agreement:** Verbs, adjectives, and nouns must agree in gender in ways English doesn't require
- **Positional orthography:** Letter forms change based on position in a word (connected script)

This paper asks: does the TinyStories scaling pattern hold for Arabic, and can we find a *measurement methodology* that actually reveals where parameter count matters?

The methodology question is crucial. If a 70B LLM judge assigns 5.00/5.00 to grammar for all models (as happened here), the measurement is useless. The paper's main methodological contribution is replacing LLM judges with **deterministic rule-based metrics** that can actually detect differences across a 40× parameter range.

## Core Technical Contribution

### Setup

Five Arabic Transformer LMs trained from scratch:
- **Parameter range:** 0.74M, 2.47M, 6.52M, 13.68M, 29.89M (approximately 40× spread)
- **Training data:** 50,003 synthetic Modern Standard Arabic stories, 76.8M tokens, fixed budget (6 epochs)
- **Baselines:** A 5-gram token-level language model and a 0.74M model trained at higher learning rate (lr=2e-3 vs default)
- **Reproducibility:** All five models retrained from a second random seed

The fixed training budget is important: results reflect what capacity buys at fixed data, not what more data buys.

### Two Axes of Measurement

**Axis 1: Surface form and lexical diversity**
- *Positional orthography errors:* Does the model produce correctly-formed Arabic letters (letters that look different depending on initial/medial/final position)?
- *Gender agreement:* Do verbs, adjectives, and nouns agree in gender?
- *MATTR-50:* Moving-Average Type-Token Ratio over 50-word windows — a length-invariant measure of vocabulary diversity

**Axis 2: Discourse entity persistence**
- Tracks whether named characters introduced in a story are referenced more than once
- Metric: fraction of characters with only a single mention ("single-mention abandoned characters")

### Why These Two Axes?

Surface form is *local* — it depends on getting the next token right given a short window of context. Discourse entity persistence is *long-range* — it requires the model to maintain a "who is in this story?" state across many sentences. The hypothesis is that small models learn local patterns quickly but struggle with long-range coherence.

## Comparison to Prior Work

TinyStories (English): Grammar quality plateaued early; narrative consistency scaled longer. The paper replicates this qualitative ordering for Arabic, but with important differences due to Arabic morphology.

The key novelty over TinyStories is:
1. Using **deterministic metrics** instead of LLM judges (which hit ceiling effects)
2. Testing on a **morphologically complex language** where even surface form is harder
3. Using **two random seeds** to separate real trends from random variation

## Reading the Results

**Surface form and lexical diversity:**

Orthographic + agreement errors stay below **0.05 per 100 words** for all five ladder rungs (the high-LR control is at 0.052). The 5-gram baseline achieves the lowest error rate (0.001 per 100 words) — it doesn't generate, it looks up, so its surface form is perfect.

MATTR-50 (lexical diversity) stays flat from 0.844 at 0.74M to 0.840 at 29.89M. This flatness is robust across both seeds — adding parameters does **not** increase lexical diversity within this parameter range.

**Takeaway:** At 76.8M tokens of training data, even the smallest Transformer (0.74M params) already achieves near-ceiling surface quality. Surface form is saturated.

**Discourse entity persistence:**

| Model | Single-mention abandoned characters |
|---|---|
| 5-gram baseline | 58.3% |
| 0.74M (seed 1) | 30.9% |
| 0.74M (high LR) | 19.9% |
| 29.89M (seed 1) | 6.9% |
| 29.89M (seed 2) | 9.9% |

The drop from 30.9% to 6.9% across the parameter range is statistically significant (p=0.0001, seed 1; p=0.0089, seed 2). Characters that appear only once drop from roughly 1-in-3 to fewer than 1-in-14 as capacity increases.

**Takeaway:** Parameter count directly buys **long-range entity tracking**. The model gains the ability to introduce a character and sustain their presence across the story.

**On LLM judges:** A 70B LLM assigned 5.00 ± 0.00 on grammar and consistency for all models (Spearman ρ=0.000) while inflating creativity scores by +1.48 points. LLM judges are **not useful** for grading tiny model outputs in this task — they can't discriminate at the bottom of the quality range.

**Verbatim memorization check:** <0.1% verbatim 12-gram corpus overlap across all models. The results aren't explainable by memorization.

## Key Notes of This Paper

**The scaling separation is the central empirical finding.** The two axes diverge cleanly:
- Surface form metrics are flat → they don't scale (saturated by 0.74M params)
- Entity persistence scales monotonically → this is what capacity buys

This is a mechanistic insight: small Transformers learn to form grammatical Arabic tokens quickly. What they can't do is maintain a *world state* (who is in this story, what are they doing) across many tokens. This requires recalling entity mentions from earlier in the context, which is a function of effective context utilization — something that seems to require model capacity.

**The MATTR-50 metric** measures vocabulary richness in a length-invariant way. By using a sliding 50-word window and averaging the type-token ratio, it avoids the problem that longer texts naturally have lower TTR. The fact that MATTR-50 is flat suggests the small models are using the same vocabulary repertoire as larger ones — they're not stuck with a small active vocabulary.

**The 5-gram baseline is a useful control.** It achieves near-perfect orthographic form (0.001 errors per 100 words) because it copies n-grams directly from the corpus. But it has 58.3% single-mention character abandonment — 5-grams can't track entities. This sets a floor: surface quality without any entity coherence.

**High learning rate control:** The 0.74M model at lr=2e-3 achieves 19.9% single-mention abandonment vs. 30.9% at default lr. Learning rate matters more for entity tracking than for surface form at this scale — a practical finding for future SLM training recipes.

## Limitations

- **Synthetic data:** All 50,003 stories are synthetically generated. Real Arabic text likely has different character distributions, more complex entities, and different orthographic patterns.
- **Fixed compute budget:** The comparison holds data constant and varies parameters. More data almost certainly helps entity tracking too — the paper doesn't disentangle capacity from data efficiency.
- **Single domain:** Story generation only. Whether the same scaling pattern holds for instruction following, reasoning, or dialogue in Arabic is unknown.
- **LLM judge failure:** The 70B judge failed to discriminate. It's unclear whether this is because the models are genuinely similar in perceivable quality, or because the judge isn't calibrated for Arabic at this quality range.
- **Small upper bound:** 29.89M parameters is tiny compared to practical Arabic SLMs (most start at 500M+). Whether entity persistence continues scaling or plateaus at some larger scale is an open question.

## Future Work

**Author-suggested directions:**
- Apply the deterministic measurement framework to other morphologically complex languages (Hebrew, Turkish, Finnish)
- Extend to real Arabic text corpora (Wikipedia, news) to test whether the saturation pattern holds beyond synthetic stories
- Study what training objective or architecture choice specifically benefits entity tracking

**Additional promising directions:**

**Arabic-specific architecture search:** Given that entity persistence is the bottleneck, architectures that explicitly maintain entity state (recurrent connections, memory modules) could outperform vanilla Transformers at this scale.

**Data quality over quantity:** The paper trains on fixed 76.8M tokens. For Arabic SLMs, synthetically generated stories may be less informative than curated entity-rich corpora (news, novels). A data quality vs. data quantity experiment would be valuable.

**Cross-lingual transfer for small models:** Arabic SLMs at the 1–30M parameter range may benefit from multilingual pre-training (transfer from closely related languages like Persian, Hebrew). The entity persistence limitation might be partially offset by prior learned entity structures.

**Scaling law extrapolation:** The paper covers a 40× parameter range. Extending to 100M–1B with the same methodology would reveal whether entity persistence keeps scaling linearly in log-parameter space or whether there's a phase transition.

**Practical recipe for other low-resource languages:** The methodology (deterministic metrics, two axes, two seeds) is a template for studying scaling in other languages where LLM judges fail or aren't available.

## Implications for Edge / On-Device Deployment

This paper has practical implications for anyone deploying Arabic NLP on constrained hardware:

**Surface quality is not the bottleneck at small scale.** Even 0.74M parameters with ~76M training tokens produces acceptable Arabic orthography and gender agreement. For applications where local surface quality is what matters (autocorrect, predictive text, transliteration), very tiny models suffice.

**Coherence is the bottleneck.** Entity persistence — and by extension, discourse coherence — requires capacity. If you need a model that can hold a conversation about a named person across multiple turns, 0.74M won't cut it; 30M is demonstrably better. At practical assistant scale (even 500M–1B), entity tracking should be strong.

**For Arabic SLM product design:** The takeaway for on-device deployment is that Arabic-language conversational SLMs need to prioritize coherence capabilities over surface quality optimizations. Surface quality saturates early; coherence is where parameter count earns its value.

**Low-resource language SLM guidance:** The methodology and finding likely generalize: for any morphologically complex language, surface form saturates before long-range coherence. Device-side language models don't need to be large to produce grammatical output — they need to be large enough to maintain world state.

## Links

[Original Paper](https://arxiv.org/abs/2612.19103)
