Title: CG-DIS: Confidence-Gated Dynamic Inference for Energy-Efficient LLMs on Consumer Laptops
Date: 2026-12-16
Category: AI/ML
Tags: SLM, AI, paper-review
Summary: CG-DIS lets a small on-device language model answer first and escalates to the larger model only when its own answer confidence falls below a calibrated gate, cutting GPU energy by 40.8% and latency by 45% with less than 3 accuracy points lost on a consumer RTX 5060 laptop.

## Why This Paper Matters

Running LLMs locally is finally possible — but energy is the wall. On a consumer laptop with two Qwen2.5 models loaded (1.5B and 7B), answering every query with the larger model costs **4.6× more GPU energy** than using the small one. For a battery-powered AI assistant, that ratio decides whether the device lasts 2 hours or 9.

The natural solution is a *router*: some model or classifier that reads the prompt and decides which model to use. The surprising empirical finding in this paper is that prompt-based routers fail dramatically for same-family model pairs. Across five benchmarks, the best prompt router (RouteLLM-BERT) beat random routing by **less than 0.6 percentage points**. The reason is structural: when both models are from the same family (e.g., Qwen2.5-1.5B and -7B), the *text* of a question is a poor signal of which model will answer it correctly — it depends on latent capability differences that text alone can't capture.

CG-DIS solves this by moving the decision point: instead of deciding before inference from the prompt, it decides *after* the small model has already run, using the small model's confidence in its own answer as the gating signal.

## Core Technical Contribution

The central idea is a **confidence gate**. After the small model M_s produces option logits for a multiple-choice question, its confidence is:

```
p(x) = max_k [ exp(z_k) / sum_j exp(z_j) ]
```

This is just the max softmax probability over answer choices — computed for free from the answering forward pass, no extra model needed.

The routing policy becomes:
- If `p(x) >= τ`: return M_s's answer (confident, no escalation)
- If `p(x) < τ`: run M_l and return its answer

The threshold `τ` is calibrated once on a development set to keep the accuracy drop below δ = 1 percentage point. After calibration, it's frozen — no retuning per benchmark.

**Why this works:** The paper proves (Proposition 1) that among all policies that escalate a fixed budget of requests, the optimal policy escalates those with the highest *expected gain from escalation* `E[Δ|u]`. For the confidence gate, this expected gain falls monotonically from 0.17–0.28 in the least confident deciles to 0.00–0.03 in the most confident — meaning a threshold on `p` is nearly optimal. For prompt routers, `E[Δ|s]` is flat across deciles (the signal has no information about where escalation helps).

**Energy model:** The expected energy under CG-DIS is:
```
E(π_τ) = e_s + ρ · e_l
```
where `ρ` is the escalation rate. Relative savings: `S(τ) = (1 - ρ) - κ` where `κ = e_s / e_l`. On the test laptop, κ = 2.04/9.33 = 0.218. With ρ = 38.4%, the predicted saving is 39.8% and the measured saving is 40.8%.

**Battery-aware controller:** A hysteresis latch activates when battery drops below 25%, shifting `τ` to a more conservative threshold `τ_eco`. Thermal guards force M_s when GPU temperature ≥ 65°C and halt inference at 78°C. The latch uses a 3-point hysteresis band to avoid chattering from percent-step battery gauge noise.

**Implementation:** Both models run with Q4_K_M quantization (1.04 GiB + 4.36 GiB = 5.40 GiB on an 8 GB GPU), loaded once at startup in llama.cpp via llama-cpp-python 0.3.19 with Vulkan backend on Windows 11. No model loads during serving — escalation just runs the already-resident 7B model.

## Comparison to Prior Work

| System | Decision point | Extra model | Measured energy | Battery/thermal |
|---|---|---|---|---|
| RouteLLM-BERT | From prompt | Yes (BERT) | No | No |
| Hybrid LLM | From prompt | Yes | No | No |
| FrugalGPT | After answer | Yes (scorer) | No | No |
| CG-DIS | After answer | None | Yes (NVML) | Yes |

The critical comparison is against prompt routers. CG-DIS is **2.4–3.6 pp more accurate** than all prompt routers at similar energy budgets (p < 10⁻⁶ for all comparisons). Random routing at the same 7B call budget achieves 72.90% accuracy; CG-DIS achieves 76.38%.

## Reading the Results

**Main table (FS-5, 4,000 questions):**

| Policy | Accuracy | Energy (J/request) | vs Always-7B |
|---|---|---|---|
| Always-7B | 79.25% | 9.33 | baseline |
| Always-1.5B | 68.28% | 2.04 | –78.2% energy |
| Random (same budget) | 72.90% | 5.48 | –41.3% |
| RouteLLM-BERT | 72.80% | 5.60 | –39.9% |
| **CG-DIS** | **76.38%** | **5.52** | **–40.8%** |

CG-DIS keeps **60.3% of requests on the 1.5B model** and closes 74% of the accuracy gap between the two models while using 40.8% less energy. It answers 45% faster on average (latency is proportional to the fraction hitting the larger model).

**Energy per correct answer** (μ): CG-DIS spends 43.0 J per additional correct answer vs. always-M_s. Prompt routers spend 60.6–78.9 J. Always-7B spends 66.4 J. This single number captures the core tradeoff: CG-DIS is the most efficient path to correct answers.

**Accuracy target caveat:** The frozen gate (calibrated on MMLU) exceeded the 1-point loss target on MMLU (0.67 pp loss) but missed it on FS-5 (2.88 pp loss). The loss concentrates on cases where 1.5B is confident but wrong — the gate cannot recover from calibrated overconfidence.

## Key Notes of This Paper

**The escalation optimality proof** is the theoretical core. The claim is that at a fixed escalation budget, accuracy is maximized by escalating those with the largest expected gain `E[Δ|u]`. For this to be achievable with a threshold, `E[Δ|u]` must be monotonically non-increasing in `u` (the signal). The paper empirically verifies this for the confidence gate `p(x)` but not for prompt scores — their `E[Δ|s]` is flat, explaining why they can't beat random routing.

**The energy model** `E(π_τ) = e_s + ρ·e_l` is a clean two-measurement characterization. Break-even condition is `1 - ρ > κ`. On this device κ = 0.218, so any escalation rate below 78.2% saves energy. At ρ = 38.4% there's comfortable headroom.

**The key formula for the battery latch:**
```
ℓ_t = 1,  if battery ≤ 25%
ℓ_t = 0,  if AC or battery ≥ 28% for two samples
ℓ_t = ℓ_{t-1}, otherwise
```
The 3% hysteresis band (25% → 28%) prevents the latch from toggling on sensor noise. Temperature 65°C forces small model; 78°C stops inference entirely — independent of charge state.

## Limitations

- **Multiple-choice only:** The gate `p(x) = max softmax over K option logits` requires discrete option labels. Free-form generation doesn't expose this signal without sampling or beam scoring.
- **Accuracy target doesn't transfer:** The 1-point loss guarantee calibrated on MMLU gives 2.88 pp loss on FS-5. Per-benchmark recalibration improves this but requires a held-out development set for each deployment domain.
- **Same-family assumption:** The method is designed for two models from the same family. For models from different families or fine-tunes, the confidence calibration might differ substantially.
- **No CPU energy:** NVML measures GPU board energy only. CPU energy from routing encoders (which run on CPU for prompt routers) is excluded — this slightly favors prompt routers in the comparison.
- **Single device:** All measurements are on one RTX 5060 laptop. The energy ratios and latency numbers may differ on other hardware, especially ARM-based devices.

## Future Work

**Author-suggested directions:**
- Extend the gate to generative tasks by using token-level uncertainty (entropy over vocabulary, not over options)
- Apply conformal calibration to give distribution-free accuracy guarantees on the threshold transfer

**Additional promising directions:**
- **Speculative decoding integration:** CG-DIS already has the small model's output; speculative decoding could use it as draft tokens for the 7B model on escalated requests, reducing the marginal cost of escalation
- **Multi-tier cascades:** Extend beyond two models to a 0.5B → 1.5B → 7B → cloud cascade with energy budgets per tier
- **Training-time co-optimization:** Train the small model explicitly to be a good *confidence predictor* for escalation, not just a good answerer — the two objectives may diverge
- **Task-adaptive thresholds:** Use task embeddings to adjust τ per query type at runtime without full recalibration
- **Memory-mapped resident inference:** As model sizes grow, the assumption that both models fit resident on 8 GB will not hold; lazy page-in strategies could extend this to 4B/32B pairs

## Implications for Edge / On-Device Deployment

CG-DIS is immediately deployable on any consumer laptop with a modern discrete GPU. The key numbers:
- **5.40 GiB** for two Qwen2.5 models (1.5B + 7B, Q4_K_M), fitting in an 8 GB GPU
- **25 s** cold start to load both models; no reload during serving
- **40.8%** energy reduction on AC; battery saver mode extends runtime further
- **45%** latency reduction on average (60.3% of requests skip the 7B model entirely)

The practical takeaway for device manufacturers: **always keep both a small and large model resident, and gate on the small model's confidence**. No router infrastructure needed. This pattern generalizes to any device that can hold two models in memory, including Apple Silicon unified memory Macs and high-end smartphones (which may reach 12–16 GB LPDDR5 by 2027).

The battery-aware controller is a deployable pattern for production: use hysteresis to avoid chattering, add thermal guards to protect hardware, and don't rely on fixed thresholds that break with 1°C temperature swings.

## Links

[Original Paper](https://arxiv.org/abs/2612.19911)
