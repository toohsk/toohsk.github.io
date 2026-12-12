Title: EfficientStream: Real-Time Streaming Video Understanding on a Phone with a 0.8B SLM
Date: 2026-12-12
Category: AI/ML
Tags: SLM, AI, paper-review
Summary: EfficientStream-0.8B combines streaming KV caching, disk-offloaded KV memory, and iterative timing correction to run a proactive video assistant on an iPhone 17 Pro at real-time speed, consuming only 8% battery per hour.

## Why This Paper Matters

Building a video assistant for smart glasses or a smartphone requires meeting three hard requirements simultaneously:

1. **Keep pace with the camera** — the model must process each second of video in under a second
2. **Remember the past** — when a user asks "where did the dog go?", the relevant frames may have been seen minutes ago
3. **Speak only when it should** — a wearable that constantly interrupts with false alerts is unusable

Prior streaming video LLMs fail on at least one of these. Rebuilding the full context at every step is too slow; keeping only a recent window forgets the past; most proactive models alert before the event and again after it. The fundamental cause of all three is **redundant work** — recomputing what was already computed, re-encoding frames that were already encoded, and generating outputs that were already generated.

This is especially hard on mobile devices: a smartphone's NPU operates under tight memory and thermal constraints with no access to the high-bandwidth GPU memory that cloud inference takes for granted.

EfficientStream addresses all three by systematically eliminating redundant work and delivers a 0.8B model that streams live video on an iPhone 17 Pro at 0.25 seconds per second of video, with a time-to-first-token of 0.12 s, for an hour on 8% of the battery.

## Core Technical Contribution

### 1. Streaming Cache

Instead of rebuilding the context from the last W chunks at every step, EfficientStream maintains a persistent cache.

The 0.8B and 2B models are built on Qwen3.5, a **hybrid architecture** that alternates three Gated DeltaNet layers for every one attention layer. The 4B uses Qwen3-VL, which is attention-only.

At step $t$, only the new chunk's $f$ frames are encoded and prefilled on top of the previous cache $\mathcal{C}_{t-1}$:

$$\mathcal{C}_t = \big(\{K^\ell_t, V^\ell_t\}_{\ell \in \mathcal{L}_A},\; \{S^\ell_t\}_{\ell \in \mathcal{L}_D}\big)$$

Where $\mathcal{L}_A$ is the set of attention layers (keeping growing KV pairs) and $\mathcal{L}_D$ is the set of Gated DeltaNet layers (keeping a fixed-size state). This caching delivers **2.6× speedup** over rebuilding.

When the window is full, the oldest step $\tau = t - W$ is evicted. This creates a gap in rotary positions that would exceed training range. The solution is **in-place RoPE re-indexing** without recomputation:

$$k^{(m-\Delta)} = R_{-\Delta}\, k^{(m)}$$

Since RoPE embeds position $m$ as a rotation $R_m$, shifting a cached key by $\Delta$ positions is simply a matrix multiplication — no original frames or layer activations need to be revisited.

### 2. Two-Level Memory

**Caption memory (question-agnostic)**: The model writes captions and summaries into a text-based memory that is always prefilled at question time. Scene boundaries are detected independently using MobileCLIP2-S0 frame embeddings (cosine similarity threshold $\kappa = 0.38$), which forces summary generation even when the model would otherwise miss the transition. Duplicate captions are removed: a new caption whose first six tokens match the previous one is replaced with `</Silence>`.

**KV memory (question-specific)**: Evicted KV blocks are written to disk with **4-bit quantization** (per-channel for keys, per-token for values). Retrieval is driven by a three-term scoring function over GPU-resident image embeddings (one per chunk):

$$r_\tau = z\big(\cos(e_\tau, \phi(q))\big) + \beta\, z\big(\log(1 + \sigma^2_\tau)\big) + \gamma\, z(\tau)$$

The three terms capture: (1) **semantic similarity** between question and frame content; (2) **sharpness** preference — frames with high Laplacian variance are more informative than blurred ones; (3) **recency** — when multiple chunks show the same object, the latest view is preferred. Each term is z-score normalized to equal weighting scale ($\beta = 0.3$, $\gamma = 1$).

Top-p selection (softmax mass ≥ 0.9 over the top-32 non-adjacent candidates) means a specific question retrieves a few precise blocks while a vague one retrieves more. Because only one embedding per chunk is kept on the GPU (not the full KV block), **retrieval is 50× cheaper** than scoring all stored keys.

**Cross-layer KV sharing** further reduces answer latency: the bottom $h = 19$ of 24 layers process the answer prompt normally; the top 5 layers reuse the KV cache of the last attention layer $h^* \leq h$. This reduces answer prefill time by ~15% with no measurable accuracy drop, because the deepest layers refine rather than build the representation.

### 3. Timing Correction

Supervised training (SFT) leaves three systematic timing errors: late answers (the model keeps answering after the event), early answers (the model alerts before the event), and derailment (one early answer cascades into missing subsequent events). These trace to two training data failures: (i) almost every training record ends at its last answer, so the model never learns what to do next; and (ii) training records contain no model-generated mistakes, causing exposure bias.

**Stage 1** extends proactive training streams with up to $K = 30$ silence steps past the final answer, correcting late answers.

**Stage 2** runs iterative on-policy correction:

$$\mathcal{L}(\theta) = -\frac{1}{|\mathcal{T}|}\sum_{t \in \mathcal{T}} \log\pi_\theta\big(c_t \mid \tilde{s}_{<t}, u_t\big) + \frac{\lambda}{|\mathcal{N}|}\sum_{t \in \mathcal{N}} \mathrm{KL}\big(\pi_\mathrm{ref}(\cdot \mid \tilde{s}_{<t}, u_t) \| \pi_\theta(\cdot \mid \tilde{s}_{<t}, u_t)\big)$$

The first term applies cross-entropy loss only on the **wrong-timed steps** $\mathcal{T} = \mathcal{E} \cup \mathcal{R}^*$ (erroneous answers plus correctly-timed labeled answers). The second term applies a KL penalty on all **correct silence steps** $\mathcal{N}$, anchoring the model to the previous checkpoint $\pi_\mathrm{ref} = \pi_k$ to prevent silent collapse (where the model learns "never answer" to minimize loss).

This selective correction is what distinguishes the method from GRPO: a sequence-level reward cannot identify which specific decision was wrong, so GRPO mostly learns to answer less overall, suppressing true alerts along with false ones. Timing correction instead names exactly the step to change.

## Comparison to Prior Work

**Baselines and results (Table 2):**

| Model | Params | Perception+Memory avg | Proactive avg | Latency (s) |
|-------|--------|----------------------|---------------|-------------|
| GPT-5.4 (closed) | — | 69.5 | 35.4 | 7.32 |
| OneStreamer | 4B | 67.5 | 49.0 | 9.02 |
| **EfficientStream-4B** | 4B | **70.4** | **54.2** | **1.64** |
| EfficientStream-2B | 2B | 65.4 | 47.2 | 0.97 |
| EfficientStream-0.8B | 0.8B | 61.1 | 40.2 | 0.85 |
| DeltaS (hybrid 9B) | 9B | 59.3 | 17.9 | 3.02 |
| Qwen3-VL | 4B | 59.5 | 36.9 | 6.05 |

Key comparisons:
- **EfficientStream-4B vs OneStreamer-4B**: +2.9% average accuracy, 5.5× faster
- **EfficientStream-2B vs all 7B models**: higher average perception+memory accuracy at 1 second latency
- **EfficientStream-0.8B vs best 7B model**: within 2%, 0.85 s answer time

The one exception is ProactiveVideoQA, where the metric rewards models that answer more frequently. OneStreamer answers almost twice as often there and scores slightly higher — a known metric limitation rather than a genuine capability gap.

## Reading the Results

### On-device benchmark (iPhone 17 Pro, 1 hour live video):

| Method | TwinPast↑ | Answer time (s)↓ | Power (W)↓ | Battery(%/h)↓ | Peak temp(°C)↓ |
|--------|----------|-----------------|-----------|--------------|--------------|
| Streamo-3B | 23.7 | 315 | 4.51 | 27.0 | 48.3 |
| MMDuet2-3B | 49.1 | 137 | 4.02 | 23.0 | 48.1 |
| ReKV-0.5B | 48.0 | 1.62 | 4.87 | 27.7 | 47.3 |
| Ours, OneStreamer setup | 41.0 | 6.54 | 2.56 | 13.8 | 40.0 |
| **EfficientStream-0.8B** | **51.0** | **0.33** | **1.48** | **7.9** | **32.9** |

The same model weights run with either the OneStreamer protocol (rebuilds context on each question) or EfficientStream's protocol. This isolation reveals that the protocol accounts for the full 1.7× battery advantage — not model size. The phone also remains in its nominal thermal state throughout the hour, while OneStreamer enters the elevated thermal state within twenty minutes.

### Component ablation (Table 3, EfficientStream-0.8B):

| Component | Speed (×) | Answer time (s) |
|-----------|-----------|-----------------|
| Rebuilt every chunk | 1.85× | 2.50 |
| + cached context | 4.80× | 2.09 |
| + KV memory retrieval | 4.83× | 2.33 |
| + 640×360 low-res | 4.61× | 1.11 |
| + 4-bit stored KV | 4.61× | **0.85** |

The low-resolution frame storage and 4-bit KV quantization together recover the latency cost of disk retrieval. The net effect is a 2.9× speed increase over rebuilding with higher accuracy on past-recall benchmarks.

## Key Notes of This Paper

### RoPE Position Re-indexing

The core mathematical insight enabling zero-recomputation cache shifting: since RoPE encodes position $m$ as a rotation $R_m$ applied to the raw key vector, the difference between position $m$ and position $m - \Delta$ is simply:

$$k^{(m-\Delta)} = R_{m-\Delta}\, k_\mathrm{raw} = R_{-\Delta}\, R_m\, k_\mathrm{raw} = R_{-\Delta}\, k^{(m)}$$

This means you can shift any cached key to a new position by applying a single rotation matrix — no original weights, no original frames, no layer activations needed. Without this trick, maintaining contiguous positions after eviction would require re-encoding the entire context.

### Three-Term Retrieval Score Design

Each term in $r_\tau$ addresses a failure mode of naive retrieval:
- **Similarity alone** fails when the user asks a vague or temporal question ("what happened before this?")
- **Similarity + sharpness** ensures that blurry frames from camera shake don't contaminate results
- **Similarity + sharpness + recency** handles the case where the same object appears in many chunks — preferring the latest visible state

The z-score normalization is what makes this work: without it, one term's range would dominate, and the multi-term balance would collapse to single-term behavior.

### Targeted Timing Correction vs. GRPO

The KL term is the linchpin of Stage 2. With hard targets on all steps, the cheapest way to minimize loss on a dataset where ~98% of steps are silence is to never answer — the model achieves low loss but misses all events. The KL term prevents this collapse by anchoring silence steps to the current model's behavior: since $\pi_k$ does answer sometimes, keeping close to $\pi_k$ means the model must continue to answer at the right moments. GRPO with a single step-agnostic reward cannot make this distinction at the per-step level.

## Limitations

1. **Fixed chunking**: 1-second chunks with 1 FPS. Fast events (a falling object, a brief gesture) spanning less than 1 second may be missed or mislocated within the tolerance window.

2. **32-chunk window**: Only 32 seconds of video remain in hot memory. Very long streams with many questions see most of their context evicted to disk, increasing TTFT.

3. **Platform specificity**: The phone results use a Swift implementation on MLX, optimized for Apple Silicon. Android devices (Qualcomm, MediaTek NPUs) may require significant re-engineering and may not achieve comparable power efficiency.

4. **Always-on vision encoder**: MobileCLIP2-S0 runs at every chunk for scene change detection, adding a fixed power overhead even during quiet periods.

5. **ProactiveVideoQA metric mismatch**: The timing-conservative design scores lower on metrics that reward frequent answering, which may understate real-world utility in conversational use cases.

6. **Training data scale**: 1.04M samples total (970K from OneStreamer-1M + 70K LLaVA-Video). Performance on highly specialized domains (medical, legal, scientific) is not characterized.

## Future Work

**Directions from the authors**: Code and model release is planned. The timing correction approach showed up to 18.5% improvement on smaller models, suggesting the 0.8B and 2B checkpoints still have room to grow.

**Promising follow-on directions**:

1. **Adaptive chunking**: Variable chunk duration based on scene dynamics — shorter for fast action, longer for static scenes. This could fix the 1-second blindspot for fast events while preserving efficiency during quiet periods.

2. **Multi-device KV sharing**: When multiple wearables observe the same environment (e.g., a team on a job site), their KV caches could be distributed across devices, reducing per-device compute while extending effective context.

3. **Privacy-preserving KV memory**: Disk-stored KV caches are essentially detailed logs of a person's life. Differentially private KV quantization or on-device encryption of stored blocks would be essential for consumer wearables.

4. **Audio-visual fusion**: The model currently processes only video. Adding audio streaming (speech + environmental sound) would enable memory queries like "when did someone say [keyword]?" and improve event boundary detection without relying solely on visual frame similarity.

5. **Cross-domain timing transfer**: The timing correction training methodology is domain-agnostic and could apply to other event detection tasks — anomaly detection in security cameras, meeting highlight extraction, industrial quality control — where the model must learn to alert at exactly the right moment.

## Implications for Edge / On-Device Deployment

EfficientStream delivers the first empirical proof that a **sub-billion-parameter model can serve as a practical proactive assistant on a consumer smartphone** — not just a demo, but a system that runs for an hour in thermal comfort with 8% battery draw.

**Takeaways for practitioners building on-device SLMs:**

1. **Hybrid architectures earn their weight for streaming**: Gated DeltaNet's fixed-size state means those layers process every new chunk at O(1) cost relative to sequence length. For streaming workloads where most of the context is "already computed," this is a significant structural advantage over attention-only models. If you're designing an edge SLM for any event-driven or streaming task, evaluate hybrid recurrent-attention architectures seriously.

2. **KV quantization to 4 bits is production-ready for retrieval**: The ablation shows 4-bit stored KV causes negligible accuracy loss and cuts storage to 25%. This is a green light for disk-offloaded KV memory in production on-device systems.

3. **Protocols matter as much as weights**: The comparison of the same weights under different inference protocols (EfficientStream vs. OneStreamer) shows a 1.7× battery difference. The engineering choices around context management, cache layout, and question-time assembly are as impactful as model architecture.

4. **Don't over-rely on RL for temporal tasks**: For problems where the model must learn exactly when to trigger, iterative supervised correction with KL anchoring outperforms GRPO at half the compute. The granularity of "which specific step was wrong" matters more than a global reward signal.

## Links

[Original Paper](https://huggingface.co/papers/2612.17232)
