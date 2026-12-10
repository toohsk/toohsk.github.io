Title: Quantization Everywhere with Rotated Fourier Surrogate (RFS): Beyond the Straight-Through Estimator
Date: 2026-12-10
Category: AI/ML
Tags: SLM, AI, paper-review
Summary: RFS replaces the Straight-Through Estimator in quantization with a principled gradient surrogate derived from a 45° rotation of the rounding function into a Fourier-representable periodic form, consistently improving quantization quality across QAT, QAD, and PTQ on LLMs, vision transformers, and CNNs with negligible computational overhead.

## Why This Paper Matters

Every quantized neural network trained with gradient descent relies on the Straight-Through Estimator (STE) to handle the non-differentiability of the rounding operation. The rounding function $\text{round}(x)$ has zero derivative almost everywhere and is undefined at half-integers—backpropagating through it is impossible. STE's solution is blunt: replace the rounding derivative with an identity function, pretending the forward pass did not round at all.

This "forward-backward mismatch" is well-known to practitioners as a source of instability and quality loss, especially at aggressive bit widths (sub-4-bit). Yet replacing STE has proven surprisingly difficult: alternatives either introduce numerical instability, require heavy hyperparameter tuning, only work for specific quantization formats (integer or floating-point but not both), or add significant computational overhead.

RFS solves all of these simultaneously. By observing that a **45° coordinate rotation transforms the staircase rounding function into a continuous periodic function**, RFS derives a smooth, well-conditioned surrogate gradient that:
- Strictly generalizes STE (reduces to STE when its amplitude parameter is zero)
- Works for both integer and floating-point quantization in a unified formulation
- Applies to weights and activations
- Covers QAT, QAD, and PTQ paradigms
- Adds negligible cost with an optimized kernel

## Core Technical Contribution

### The Rotation Insight

The core observation is geometric. The rounding function $x_q = \text{round}(x)$ forms a staircase in the $(x, x_q)$ coordinate system—discontinuous and impossible to differentiate meaningfully. Applying a 45° counterclockwise rotation introduces new coordinates:

$$t = \frac{x + x_q}{\sqrt{2}}, \quad f(t) = \frac{x_q - x}{\sqrt{2}}$$

Under this transformation, the staircase becomes a **continuous periodic triangle wave** with fundamental period $T = \sqrt{2}$:

$$f(t) = \frac{1}{2\sqrt{2}}\left(1 - 4\left|\left\{\frac{t - T/4}{T}\right\} - \frac{1}{2}\right|\right)$$

where $\{\cdot\}$ is the fractional-part operator. The triangle wave is periodic and square-integrable, so it admits an exact Fourier series:

$$f(t) = -A \sum_{m=0}^{\infty} \frac{(-1)^m}{(2m+1)^2} \sin\left((2m+1)\sqrt{2}\pi t\right)$$

where $A = \frac{2\sqrt{2}}{\pi^2}$ is the exact Fourier amplitude.

### The RFS Surrogate Gradient

Truncating the Fourier series after $M+1$ terms, mapping back to original coordinates, and implicitly differentiating with respect to $x$ yields the RFS surrogate gradient:

$$g_{\text{RFS}}(x, x_q, A, M) = \frac{1 - A\sqrt{2}\pi \sum_{m=0}^{M} \frac{(-1)^m}{2m+1} \cos\left((2m+1)\pi(x + x_q)\right)}{1 + A\sqrt{2}\pi \sum_{m=0}^{M} \frac{(-1)^m}{2m+1} \cos\left((2m+1)\pi(x + x_q)\right)}$$

For the first-order approximation ($M=0$), this simplifies to:

$$g_{\text{RFS}}(x, x_q, A) = \frac{1 - \sqrt{2}\pi A \cos\left(\pi(x + x_q)\right)}{1 + \sqrt{2}\pi A \cos\left(\pi(x + x_q)\right)}$$

This is a **damped cosine modulation** of the STE identity. When $A = 0$, $g_{\text{RFS}} = 1$, recovering STE exactly. For $A > 0$, the gradient is modulated by the structure of the rounding operator: near quantization boundaries (where $|x - x_q|$ is large), the cosine argument approaches $\pm\pi$ and the gradient is dampened; near quantization centers (where $x \approx x_q$), the gradient is amplified. This modulation directs optimization effort toward values that are on the boundary of a quantization bin—precisely where gradient information is most valuable.

The backward pass in RFS replaces the STE identity with:

$$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial x_q} \cdot g_{\text{RFS}}(x, x_q, A)$$

### Unified INT and FP Quantization

A key implementation challenge is that floating-point (FP) quantization is non-uniform: the spacing between quantization levels varies with magnitude, unlike uniform integer quantization. RFS handles this through **locally normalized rounding**: before applying the RFS surrogate, FP values are locally normalized so that the quantization step size is 1 in the normalized space. This allows the same RFS surrogate to apply to FP4, FP8, and other floating-point formats without modification.

### Activation Quantization Variant

For activation quantization, the scaling factor $s$ is **shared across a tensor** rather than element-wise, creating a gradient coupling issue: the RFS gradient for each element modulates the shared scaling factor's gradient in potentially conflicting directions. RFS introduces a **normalized variant** that stabilizes this by normalizing the per-element gradients before accumulation, mitigating the distortion caused by heterogeneous activation distributions.

## Comparison to Prior Work

RFS is compared against STE and four main alternatives:
- **DSQ** (Soft-Rounding): replaces rounding with parameterized tanh; works well for CNNs but not for LLMs due to sharpness sensitivity
- **EWGS** (Gradient-Scaling): scales gradients using local quantization error; adds moderate overhead and is noise-sensitive
- **FDA-BNN** (Fourier for Binary): truncated Fourier in original coordinates for binary networks; oscillates, requires extra noise adaptation module
- **STE**: the universal baseline

Key properties comparison:

| Property | STE | RFS | DSQ | EWGS |
|----------|-----|-----|-----|------|
| Forward mechanism | Exact round | Exact round | Soft round | Exact round |
| Hyperparameters | None | Amplitude A | Sharpness α | Scaling δ |
| Gradient boundedness | Constant | Bounded | Unbounded (α→0) | Bounded |
| Recovers STE | — | Yes (A=0) | No | Yes (δ=0) |
| Generality | Multi-bit INT/FP, W/A | Same as STE | Primarily CNNs | Primarily CNNs |

Experimental coverage includes LLMs, diffusion language models, vision transformers, and CNNs across QAT, QAD, and PTQ on tasks including language modeling, image classification, and reasoning post-training. RFS shows **consistent improvements** over strong STE baselines in all tested settings.

## Reading the Results

The breadth of experiments is itself a signal: unlike prior alternatives that excel in one setting and regress in others, RFS shows no negative cases in the reported experiments. This matters for practitioners: adopting a new gradient surrogate carries the risk of unexpected regressions in edge cases. RFS's combination of theoretical guarantees (bounded gradients, well-conditioned region analysis) and empirical breadth suggests it is safer to adopt than setting-specific alternatives.

The improvements are **incremental rather than dramatic**—typically 0.1–0.5 perplexity points for LLMs, 0.5–2% accuracy points for classification at INT8. This is consistent with what a better gradient estimator can do without changing the quantization objective itself. The magnitude of gain is larger at aggressive bit widths (INT4 and below) where STE's mismatch problem is most severe.

## Key Notes of this Paper

### Why the Rotation Works: Geometric Intuition

The 45° rotation is not arbitrary. The rounding function $x_q = \text{round}(x)$ has a simple geometric property: on the integer lattice, the error $x_q - x$ satisfies $|x_q - x| \leq 0.5$ by definition. This constrains the function's graph to stay within a band of width 1 around the diagonal. At 45°, this band becomes a horizontal strip of amplitude $1/(2\sqrt{2})$ around zero—the triangle wave's amplitude. The rotation "opens up" the structure that the staircase hides in the original coordinates.

The Fourier series for the triangle wave converges rapidly: the $m=0$ term captures the dominant structure, and the $m=1$ term adds less than 10% of the fundamental's energy. This means the first-order approximation ($M=0$) already encodes nearly all of the rounding structure, explaining why the simplest version of RFS is sufficient in practice.

### The Amplitude Parameter A

The amplitude $A$ controls how strongly the gradient is modulated by the rounding structure. The exact Fourier amplitude is $A = \frac{2\sqrt{2}}{\pi^2} \approx 0.286$. The paper treats $A$ as a **damping parameter** rather than fixing it at the exact value, allowing the user to balance between full STE ($A=0$) and full rounding-aware modulation ($A = 0.286$).

The well-conditioned region for $A$ is derived analytically. For $M=0$, the gradient $g_{\text{RFS}}$ remains in $[\epsilon, 1/\epsilon]$ for some $\epsilon > 0$ as long as $A < \frac{1}{\sqrt{2}\pi} \approx 0.225$. This provides a theoretical upper bound on $A$ for stable optimization, and the exact Fourier value (0.286) lies slightly above this bound—which is why the paper uses a slightly damped $A < 0.286$ in practice.

## Limitations

1. **Incremental gains**: RFS improves on STE but does not change the fundamental quantization objective. Very-low-bit (1-bit, binary) quantization may require more radical architectural changes.
2. **New hyperparameter**: While RFS has only one hyperparameter ($A$), it adds tuning complexity for users who must set it. The paper uses a fixed $A$ across all experiments, suggesting the default is robust, but this is not formally proven.
3. **Activation overhead**: The normalized activation variant adds more complexity than the weight variant; activation quantization gains are smaller than weight quantization gains in reported experiments.
4. **No end-to-end deployment results**: The paper measures quality metrics (perplexity, accuracy) but does not report wall-clock inference speedup or memory savings from the resulting quantized models.

## Future Work

RFS addresses the **gradient estimation** problem in quantization. Complementary open problems include:
- **Optimal bit-width allocation**: RFS improves the quality of quantization at any fixed bit-width assignment, but which layers deserve more bits is a separate (and harder) problem.
- **Learned quantization step sizes**: Combining RFS with methods that jointly optimize quantization step sizes ($s$ in the formulation) rather than treating them as fixed.
- **Post-training calibration**: Applying RFS-inspired gradient analysis to improve PTQ calibration data selection.

## Implications for Edge / On-Device Deployment

Sub-4-bit quantization is the target regime for deploying LLMs on memory-constrained hardware. A 7B model at INT4 fits in ~3.5 GB—comfortably within a high-end mobile device's available memory. STE's gradient mismatch is most damaging exactly here, making RFS particularly valuable for this regime.

Practically, RFS is a **drop-in improvement**: because it modifies only the backward pass and reduces to STE at $A=0$, any existing QAT or PTQ training pipeline can adopt it by swapping the backward gradient computation. The negligible overhead (a cosine evaluation per quantized value) means there is no inference-time cost—the benefit shows up purely in training quality.

For edge deployment of SLMs specifically, the most likely impact is at INT4 weight-only quantization of 1–7B models, where RFS's improvements to the QAT quality proxy should reduce the accuracy gap between quantized and full-precision models by 10–30%, based on the patterns visible in the paper's LLM experiments.

## Links

[Original Paper](https://arxiv.org/abs/2612.00568)
