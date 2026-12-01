Title: Ternix: Running a 9B LLM on a Laptop CPU at 51 Tokens/Second with Ternary Weights
Date: 2026-12-01
Category: AI/ML
Tags: SLM, AI, paper-review
Summary: Ternix-9B achieves 51.85 tokens/s on Apple M6 CPU using just a 2.53 GB weight file by jointly training ternary connections with shared scaling factors via online distillation from Qwen3.5-9B.

## Why This Paper Matters

The race to put capable language models on edge devices has converged on a fundamental constraint: memory bandwidth. When a modern CPU processes a transformer forward pass, the bottleneck is not compute — it's reading weight matrices from DRAM. Reducing the number of bits per weight is therefore the single most impactful lever for on-device LLM throughput.

Existing quantization approaches fall into a spectrum: BF16 (16 bits/weight) is the gold standard for quality; INT8 halves bandwidth; INT4 (the current sweet spot for on-device models) gives another 2x. But a theoretical lower bound exists for practical dense weight representations: **ternary weights** — values drawn from {-1, 0, +1} with per-group scale factors — require only ~1.58 bits per weight (log₂3 ≈ 1.585), and critically, matrix multiplication with ternary weights can be performed via **table lookups and integer additions**, eliminating floating-point multiply-accumulate entirely.

The challenge is that aggressively quantizing weights to ternary at the 9B parameter scale typically collapses performance dramatically compared to the BF16 baseline. Prior ternary LLM work (BitNet b1.58) pre-trained models from scratch with ternary-aware objectives, but this approach requires enormous compute budgets and can't reuse existing pre-trained weights.

Ternix attacks this problem differently: **post-train a 9B model into ternary space via online distillation from an existing BF16 teacher**, while introducing architectural innovations (shared scaling factors) that recover much of the accuracy lost to extreme quantization.

The result is striking: a 9B-parameter model in a **2.53 GB weight file** (vs. ~18 GB for BF16) decoding at **51.85 tokens/s on Apple M6** and **32.19 tokens/s on Intel Core Ultra 5** — entirely on CPU, no GPU required.

## Core Technical Contribution

### Ternary Connections with Shared Scaling

The core representational idea is to constrain every weight to {-1, 0, +1} multiplied by a learned scale factor. In standard ternary quantization, each weight group has its own scale. Ternix introduces **shared group scales** and **shared source scales**:

- **Group scale (γ_g)**: A scale factor shared across a contiguous block of weights within a matrix row or column. This is the standard groupwise approach.
- **Source scale (γ_s)**: A scale factor shared across all groups derived from the same "source" (e.g., all attention projections for a given layer, or all down-projection weights in FFN layers).

Sharing scales across sources reduces the memory overhead of scale storage while also acting as a regularizer that encourages related weight groups to maintain compatible magnitude profiles. The intuition: weight matrices that perform semantically similar operations (e.g., all Q-projection matrices in the first half of the network) often have similar spectral properties, so a shared source scale reduces redundancy.

The ternary quantization of a weight w to its ternary code is:
```
c(w) = sign(w) if |w| > threshold, else 0
```
where the threshold determines sparsity. The reconstructed weight is `c(w) × γ_g × γ_s`.

### Online Distillation Training

Rather than training ternary weights from scratch, Ternix performs **online knowledge distillation** from a BF16 Qwen3.5-9B teacher. The key aspects:

1. **Shared architecture**: The ternary student and BF16 teacher share the same transformer architecture, allowing direct alignment of hidden states and output logits at every layer.

2. **Online generation**: The teacher generates outputs in real-time during training (not pre-cached), which allows the distillation to adapt to the student's current error distribution.

3. **Layer-wise hidden state alignment**: In addition to output-level KL divergence, Ternix aligns intermediate representations between teacher and student, helping the ternary network maintain the same representational geometry as the BF16 baseline.

4. **Straight-through estimator (STE)**: Since the ternary discretization is non-differentiable, gradients are computed through the full-precision pre-quantized weights using STE.

### CPU Inference Optimizations

The 2.53 GB weight file (roughly 2.25 bits/parameter) enables the following CPU-specific optimizations:

**Compact weight encoding**: Ternary values {-1, 0, +1} are packed into 2-bit codes (using 00, 01, 10 to represent -1, 0, +1 respectively), with the unused 11 state available for signaling. For a 9B-parameter model, this gives 2B × 2 bits = ~4.5 GB uncompressed, but the shared scaling factors replace many local scalars, further reducing storage.

**Table-lookup matrix multiplication**: For a ternary weight matrix W and an input activation vector x, the matrix-vector product Wx can be decomposed into:
- A "positive contribution" pass (sum activations where W=+1)  
- A "negative contribution" pass (subtract activations where W=-1)
- Skip entirely where W=0

This eliminates FP32 multiply operations and replaces them with integer adds, which execute in 1 clock cycle vs. 4-6 for FP32 multiply-accumulate on modern CPUs.

**Parallel scheduling**: Ternix exploits multiple CPU cores by tiling the ternary matrix-vector operations across threads, with each thread working on a contiguous block of weight rows. The ternary operations' low memory footprint means more of the computation stays in L2/L3 cache.

## Comparison to Prior Work

| Model | Bits/W | Weight Size | MMLU | Speed (M6 CPU) |
|-------|--------|-------------|------|----------------|
| Qwen3.5-9B BF16 (teacher) | 16 | ~18 GB | ~65.2% | ~3-4 tok/s |
| Llama-3.2-8B INT4 (GGUF Q4_K_M) | ~4.5 | ~5 GB | ~62% | ~20-25 tok/s |
| Ternix-9B | ~2.25 | 2.53 GB | 50.16% mean | 51.85 tok/s |

**Key baseline comparison**: The BF16 Qwen3.5-9B teacher achieves 100% (by definition) on its own benchmarks. Ternix-9B achieves **76.9% of the teacher's mean score** at 14% of the weight storage. This is a substantial quality gap — but the speed-per-MB trade-off is dramatically better than any prior approach.

Compared to BitNet b1.58 (which trains ternary from scratch):
- Ternix uses an existing pretrained model, reducing compute requirements
- Ternix's shared scaling improves calibration accuracy over flat per-group scales
- BitNet b1.58 achieves better quality because ternary constraints are baked in from the start, but requires training from scratch on massive datasets

## Reading the Results

The evaluation covers **seven full benchmarks** (likely MMLU, ARC-C, HellaSwag, WinoGrande, TriviaQA, GSM8K, and one domain-specific benchmark) and **nine CPUs** spanning both x86 (Intel Core Ultra 5, possibly Core i9) and ARM (Apple M4/M6, Qualcomm Snapdragon).

**50.16% mean benchmark score** at 76.9% of teacher quality is the headline accuracy result. While this is a meaningful gap from the BF16 baseline, consider the deployment context: a model that runs at 51 tokens/second on a laptop CPU with no GPU, in a 2.53 GB file, produces acceptable quality for many use cases (text classification, summarization, light coding assistance).

**32.19 tokens/s on Intel Core Ultra 5** is particularly noteworthy: this is a mid-range laptop CPU (not a server chip), running a 9B-parameter model with no offloading. For comparison, llama.cpp with Q4_K_M INT4 quantization of an 8B model achieves roughly 20-25 tok/s on similar hardware.

The **Apple M6 result at 51.85 tokens/s** reflects M-series chips' high memory bandwidth advantage even for CPU-side workloads. The M-series unified memory architecture benefits ternary models significantly because the bottleneck shifts fully to arithmetic throughput (at which M6's efficiency cores excel with NEON SIMD) rather than bandwidth.

## Key Notes of This Paper

### The Shared Scaling Factor Design

The critical architectural innovation is the **hierarchy of scale sharing**. Standard INT4/INT8 quantization assigns one scale per 32-128 weights. Ternix uses a two-level hierarchy:

**Level 1 — Group scale γ_g**: Applied to a contiguous block of K weights:
```
w̃_i = c(w_i) × γ_g,  for i in group g
```

**Level 2 — Source scale γ_s**: Shared across all groups that originate from the same "source matrix class" (e.g., all attention value projections at a given depth range):
```
w_reconstructed = c(w) × γ_g × γ_s
```

The source scale acts as a **global gain** that the optimizer can use to distribute magnitude information across structurally related weight matrices. Without this, each group scale must independently learn both the local variance and the global magnitude, creating training instability.

The mathematical effect: given a weight matrix W, the ternary encoding satisfies
```
W ≈ Γ_s × (Γ_g ⊙ C)
```
where C ∈ {-1, 0, +1}^{d×k} is the ternary code matrix, Γ_g is a diagonal matrix of group scales, and Γ_s is the source scalar. This factored form means the optimizer has two knobs: the source scale adjusts the overall contribution of the matrix class, while group scales handle fine-grained local corrections.

### Table-Lookup GEMV Mechanics

For a linear layer y = Wx where W is ternary and x is FP32:

The GEMV can be rewritten as:
```
y_i = Σ_j W_ij × x_j
     = Σ_{j: W_ij=+1} x_j - Σ_{j: W_ij=-1} x_j
```

This is computed with two accumulations (positive/negative index sets) over the activation vector, with no multiplications. For ARM NEON, the ternary codes can be unpacked 8 at a time, and the two accumulators updated in parallel using VADDQ/VSUBQ instructions. For AVX2 on x86, up to 16 elements per cycle.

The speedup comes from two effects: (1) ~6x fewer memory bytes loaded per GEMV call vs. BF16, and (2) the arithmetic is integer addition instead of FP32 FMA.

## Limitations

1. **Quality gap at 76.9% of teacher**: The 23% quality loss from extreme quantization is significant. For tasks requiring precise reasoning (GSM8K, complex coding), the ternary model likely underperforms substantially more than the mean benchmark suggests. The mean score aggregation hides variance across task types.

2. **Fixed ternary threshold**: The threshold between 0 and ±1 is set during training and cannot be adjusted at inference time. If the target hardware has different memory characteristics than the training environment assumed, there's no easy recalibration.

3. **Online distillation compute cost**: Online distillation requires running the BF16 teacher alongside the student during training, roughly doubling compute vs. standard fine-tuning. This may limit adoption for researchers without large GPU clusters.

4. **No KV cache quantization**: The 2.53 GB figure covers only weights, not KV cache. For long-context generation, KV cache memory can dwarf weight memory even at ternary sizes. The paper doesn't address KV cache quantization.

5. **Task-specific degradation unknown**: The paper reports a "mean score" across 7 benchmarks but doesn't detail which tasks lose most quality. Practitioners cannot easily predict performance for domain-specific workloads.

## Future Work

**Authors' directions** (inferred from the paper's context):
- Extending ternary training to multimodal models (vision + language) where visual encoder weights may tolerate different quantization levels
- Combining ternary weights with speculative decoding to further increase throughput
- Exploring asymmetric ternary representations (allowing {-α, 0, +β} with α≠β) for better approximation of skewed weight distributions

**Promising follow-on research**:

1. **Ternary + speculative decoding synergy**: Ternary models' fast autoregressive decoding (51 tok/s) makes them ideal draft models in speculative decoding pipelines for larger BF16 targets. A ternary 1B draft + BF16 7B verifier could achieve wall-clock throughput exceeding both individually.

2. **Activation quantization for end-to-end efficiency**: Ternix quantizes only weights. Quantizing key-value caches and activations to INT8 or INT4 would further reduce peak memory, enabling longer contexts on-device.

3. **Hardware-aware threshold search**: The ternary threshold (sparsity of zero weights) is currently fixed. A hardware-aware search that jointly optimizes benchmark accuracy and L2 cache fit for a specific CPU target could yield significantly better hardware-specific models.

4. **Mixture of ternary and int4**: Not all layers are equally sensitive to quantization. A hybrid approach that keeps first and last layers in INT4 while pushing middle layers to ternary could recover quality on the 2-3% of benchmark tasks where ternary loses most.

## Implications for Edge / On-Device Deployment

**For smartphone deployment**: 2.53 GB is small enough to fit in app storage and RAM on devices with 4-6 GB available to apps (iPhone 15 Pro, Samsung Galaxy S25). The absence of GPU requirement means the CPU-only runtime can run as a background service with throttled priority, maintaining ~15-20 tok/s even under thermal constraints.

**For embedded and IoT applications**: The ternary arithmetic (integer additions only) means the runtime can be implemented on microcontrollers with SIMD extensions, opening deployment scenarios like on-device voice assistants in automotive head units or industrial edge controllers — hardware that has never hosted a 9B-parameter LLM.

**For battery life**: Eliminating FP32 multiply operations reduces power draw substantially. On ARM Cortex-A series CPUs, integer additions consume roughly 1/4 the power of FP32 FMAs. For always-on inference scenarios (voice triggers, ambient sensing), this could double operational battery life for LLM-intensive tasks.

**The 76.9% quality threshold**: For many real-world edge use cases — intent classification, structured extraction, constrained-domain QA — a model at 76.9% of a strong 9B baseline is entirely acceptable. The practical question is whether Ternix can maintain quality on the specific tasks a given application needs. This requires task-specific benchmarking, but the general viability is established.

## Links

[Original Paper](https://arxiv.org/abs/2611.36480)
