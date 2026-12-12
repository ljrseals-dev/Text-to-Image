# Part III: CPU Inference Engineering — Making DiT Models Run Without a GPU

## Chapter 5: The CPU Bottleneck and Its Mitigations

### 5.1 Why Diffusion Models Are Sensitive to Quantization

Diffusion models are notably more sensitive to quantization than autoregressive language models. The reason is architectural and statistical. A language model's output is a probability distribution over a discrete vocabulary; small perturbations in the logits caused by weight quantization often leave the argmax unchanged, so the generated text remains coherent. A diffusion model's output is a continuous image; quantization errors accumulate across denoising steps and manifest as visible artifacts—color banding, loss of fine texture, distorted geometry, and illegible text.

The sensitivity is not uniform across the model. The early layers of the DiT, which process the noisiest inputs, are relatively robust to quantization because their outputs are smoothed by subsequent layers. The later layers, which refine high-frequency detail, are far more sensitive. The text encoder is also highly sensitive: quantizing the CLIP text encoder to Q4 can degrade prompt adherence even when the DiT backbone is kept at higher precision.

The practical implication for CPU inference is that the quantization strategy must be component-aware. A blanket Q4 quantization of the entire pipeline—DiT, text encoder, and VAE—is the fastest path to a small memory footprint, but it is also the fastest path to unacceptable quality degradation. The harness methodology treats the DiT, text encoder, and VAE as separate quantization axes precisely because their sensitivities differ.

The empirical rule, derived from community benchmarks and confirmed by the harness runs described in Part V, is that the DiT backbone tolerates Q4_K_M with modest quality loss, the text encoder should be kept at Q6_K or Q8_0, and the VAE should be kept at Q8_0 or BF16 if memory permits. The VAE is small (typically under 500 MB) and its decode step has a disproportionate impact on final image quality, so quantizing it aggressively is a false economy.

### 5.2 Intel's CPU Quantization Stack

The Intel Extension for PyTorch (IPEX) and the broader Intel-extension-for-transformers toolchain provide a quantization path that is distinct from the GGUF ecosystem. IPEX supports weight-only quantization (WOQ) at W4A16 and W8A16, where the weights are quantized to 4 or 8 bits but the activations remain in BFloat16. This is the same quantization strategy that GPTFast uses for language models, adapted for diffusion.

The advantage of WOQ is that it preserves activation precision, which matters for diffusion models because the denoising trajectory is sensitive to the dynamic range of activations. The disadvantage is that WOQ does not reduce activation memory, so the peak memory footprint is higher than with full integer quantization (W8A8 or W4A8). For a home-CPU system with 16 GB of RAM, WOQ at W4A16 for a 6B DiT is feasible: the weights occupy approximately 3 GB, and the activations peak at 2–3 GB during inference, leaving headroom for the text encoder and VAE.

The IPEX toolchain is less mature than llama.cpp for diffusion models, and the model coverage is narrower. Ming-Image and SDXL have IPEX quantization recipes; Qwen-Image-Edit and FLUX Kontext do not, as of this writing. The harness catalogs IPEX as a runtime axis and flags configurations where IPEX support is unavailable as "runtime gap—GGUF only" or "runtime gap—PyTorch native only."

### 5.3 PyTorch 2.5 CPU Acceleration

PyTorch 2.5 introduced a set of CPU optimizations that significantly narrow the gap between CPU and GPU inference for diffusion models. The Diffusion Fast backend, developed by Intel's PyTorch team, combines three techniques: BFloat16 precision, torch.compile for kernel fusion, and SDPA (Scaled Dot-Product Attention) for efficient attention computation.

The measured acceleration is substantial: on Intel Xeon processors, Diffusion Fast achieves a 3.91× speedup over FP32 for Stable Diffusion XL. This speedup is not a micro-optimization; it is the difference between a 30-second generation and an 8-second generation at 512×512.

The torch.compile component deserves detailed attention because its behavior on CPU differs from GPU. On CPU, torch.compile fuses pointwise operations, eliminates Python overhead, and generates vectorized kernels that exploit AVX-512 or AMX instructions. The compilation itself is not free: the first inference call triggers a compilation pass that can take 30–90 seconds for a large DiT. Subsequent calls reuse the compiled graph. The harness records compilation time separately from inference latency and excludes the first call from latency measurements.

The practical configuration for torch.compile on CPU is:

```python
torch.compile(model, mode="max-autotune", dynamic=False)
```

The `dynamic=False` flag is critical: it tells the compiler to specialize the generated kernels for the specific tensor shapes used during inference. If dynamic shapes are required (for variable resolutions), `dynamic=True` avoids recompilation but sacrifices some optimization. The harness benchmarks both settings and records the trade-off.

### 5.4 GGUF on CPU

The GGUF format, popularized by llama.cpp, has become the dominant quantization container for open-weight diffusion models. GGUF supports a range of quantization types, from Q2_K (2-bit with k-quant blocking) through Q8_0 (8-bit), with intermediate options like Q4_K_M (4-bit, medium quality) and Q5_K_M (5-bit, medium quality).

The critical operational lesson for CPU inference is the `--allow-requantize` trap. When a GGUF model is already quantized—say, at Q8_0—and you requantize it to Q4_K_M, the quantization error from the first pass is compounded by the error from the second pass. The result is a model that is measurably worse than a Q4_K_M quantization produced directly from the native FP16 or BF16 checkpoint. The llama.cpp documentation explicitly warns against this, but the warning is easy to miss.

The harness enforces a provenance rule: every GGUF used in a benchmark must record whether it was quantized from the native checkpoint or requantized from an existing GGUF. Configurations that use requantized GGUFs are flagged as "provenance risk" and their quality metrics are discounted accordingly.

The other GGUF operational detail that matters for CPU inference is the choice of quantization type for the text encoder. CLIP-L and T5-XXL are typically distributed as separate GGUF files or as part of the diffusion model's GGUF package. The harness treats the text encoder quantization as a separate axis and benchmarks it independently. The empirical finding is that Q4_K_M for the DiT and Q6_K or Q8_0 for the text encoder is the Pareto-optimal combination for most objectives.

### 5.5 OpenVINO and ncnn for Restoration and Enhancement

The generative DiT is not the only model in the pipeline. Restoration and enhancement models—Real-ESRGAN for upscaling, face restoration models, and denoising models—are smaller and more quantization-tolerant, but they still benefit from CPU-specific optimization.

OpenVINO provides a quantization and inference path for Intel CPUs that is particularly effective for convolutional restoration models. Real-ESRGAN converted to OpenVINO INT4 achieves inference speeds that are competitive with GPU implementations for small images, and the quality degradation from INT4 quantization is minimal because the model's convolutional inductive biases are robust to weight perturbation.

ncnn provides a portable alternative that does not require the OpenVINO runtime. The Real-ESRGAN ncnn implementation is distributed as a standalone executable that includes all binaries and models, with no CUDA or PyTorch dependency. This is the lowest-friction path to CPU upscaling: download the executable, run it from the command line, and the output is upscaled with no Python environment or model management overhead.

The harness treats restoration and enhancement as a separate task category within the search space. The objective for this category is typically `max_upscale_quality_subject_to_latency`, where quality is measured by perceptual metrics (LPIPS against high-resolution references) and latency is measured for a fixed input resolution.

---

## Chapter 6: Architecture Modifications for CPU Viability

### 6.1 Smaller DiT Backbones

The most direct lever for CPU viability is parameter count. A 6B DiT at Q4_K_M occupies approximately 3.5 GB of memory and requires roughly 2–3 GB of activation memory during inference, for a total footprint of 6–7 GB. A 12B DiT at the same quantization occupies 7–8 GB and requires 4–5 GB of activations, for a total of 12–13 GB. On a 16 GB system, the 6B model fits with comfortable headroom; the 12B model fits only if the text encoder and VAE are kept at low precision and the operating system's memory pressure is managed carefully.

Ming-Image 0.2 Design (6B) and Z-Image-Turbo (6B) are the primary candidates for Tier 2 systems. Both are diffusion transformers, both have GGUF quantization ecosystems, and both are designed for efficient inference. The choice between them is a choice between quality and speed: Ming-Image prioritizes typography and composition, Z-Image-Turbo prioritizes latency. The harness scores both against the relevant objectives and does not assume that one dominates the other.

For Tier 3 systems (32 GB), FLUX.1 Kontext (12B) becomes viable at Q4_K_M, and Qwen-Image-Edit (20B) becomes viable at Q3_K_M or Q4_0 with careful memory management. The larger models offer better editing consistency and text precision, but the memory headroom is thin, and the risk of out-of-memory failures during long generation sequences is real.

### 6.2 Reduced Sampling Steps

Nano Banana-class models typically use twelve or more sampling steps. The reason is that multi-step generation with interleaved inspection benefits from finer denoising trajectories: each step makes a smaller correction, and the model's ability to inspect intermediate states is more useful when those states are close to the final output.

CPU inference demands four to eight steps. The latency of a single DiT forward pass at 512×512 on a consumer CPU is typically 1–3 seconds, depending on the model and runtime. Twelve steps at 2 seconds per step is 24 seconds per image—acceptable for some applications but prohibitive for interactive editing. Four steps at 2 seconds per step is 8 seconds, which is on the edge of interactive.

The solution is step distillation or consistency models. A distilled model learns to produce the same output in four steps that the full model produces in twelve or more. The quality trade-off is real but manageable: a well-distilled 6B model at four steps can match the perceptual quality of a non-distilled model at eight steps for many prompts, though it may struggle with complex compositions or fine typography.

The harness treats step count as an axis within the runtime configuration rather than as a separate dimension. The objective function for step count is `max_quality_subject_to_latency`, where the latency ceiling is defined by the target application (e.g., 10 seconds for interactive use, 60 seconds for batch generation).

### 6.3 Resolution vs. Speed

The resolution ceiling for home-CPU inference is not 1024×1024. It is 512×512 for most models and hardware tiers, and 768×768 only for the most favorable combinations (6B model at Q4_K_M, 16+ CPU cores, torch.compile with static shapes).

The reason is attention cost. At 1024×1024 with a patch size of 2, the DiT processes a sequence of approximately 262,000 tokens. Full self-attention on this sequence is O(n²) in time and memory—infeasible on CPU without architectural modifications like windowed attention or linear attention, which most open-weight DiTs do not implement. At 512×512 with patch size 2, the sequence is approximately 65,000 tokens, which is still large but manageable with SDPA and memory-efficient attention implementations.

The practical strategy is to generate at 512×512 or 768×768 and upscale with a restoration model. Real-ESRGAN at 4× upscaling can produce a 2048×2048 output from a 512×512 generation, and at 2× upscaling a 1536×1536 output from a 768×768 generation. The upscaling does not add new semantic content—it cannot fix a composition error or render text that the generator failed to produce—but it does improve perceived sharpness and reduce the visibility of generation artifacts.

The harness records resolution as part of the configuration tuple and benchmarks the quality-latency trade-off at 512×512, 768×768, and 1024×1024. The 1024×1024 configurations are typically excluded from Tier 2 rankings due to latency and memory constraints, but they remain in the catalog for Tier 3 and Tier 4 systems where the attention cost is more manageable.

### 6.4 CPU Offloading as a Non-Option

On a GPU system, CPU offloading is a memory management technique: layers of the model that are not currently needed are moved to CPU RAM, and the GPU processes the active layers. This allows a model larger than VRAM to run, at the cost of PCIe transfer latency.

On a CPU-only system, this technique is meaningless. There is no "offload to GPU" because there is no GPU. The entire model must fit in RAM and execute on CPU cores. The optimization target is not memory transfer latency; it is memory bandwidth and compute throughput.

This changes the optimization landscape in ways that GPU-centric guides do not address. The primary bottleneck for CPU inference is memory bandwidth: the rate at which the CPU can load model weights from RAM into cache. A 6B model at Q4_K_M is approximately 3.5 GB. If the CPU's memory bandwidth is 50 GB/s, loading the entire model once takes 70 milliseconds. A single forward pass may load the model weights multiple times (once per layer, or more depending on the implementation), so the effective bandwidth requirement is several times higher.

The practical implications are:

- Memory bandwidth matters more than core count for single-image inference. A CPU with 8 cores and DDR5-5600 (89.6 GB/s bandwidth) may outperform a CPU with 16 cores and DDR4-3200 (51.2 GB/s bandwidth) for memory-bound diffusion inference.
- Model quantization reduces bandwidth pressure proportionally to the bit-width reduction. Q4_K_M loads half the bytes of Q8_0 for the same number of parameters, which is why quantization is not just a memory-saving technique but a latency-reducing one.
- torch.compile and kernel fusion reduce the number of memory passes by fusing operations that would otherwise require separate reads and writes of intermediate activations. This is why torch.compile delivers a larger speedup on CPU than on GPU for memory-bound workloads.

The harness hardware descriptor must therefore include memory bandwidth (measured or specified) as a first-class property. A benchmark that reports CPU model and core count but omits memory bandwidth is not reproducible.

### 6.5 The Attention Ceiling

The attention mechanism is the architectural feature that most directly limits CPU viability for DiTs. Unlike convolutional layers, which have local receptive fields and O(n) complexity in sequence length, self-attention has a global receptive field and O(n²) complexity. For image generation at high resolution, this is the dominant computational cost.

Several mitigations exist, each with trade-offs:

- **Patch size:** Increasing the patch size from 2 to 4 reduces the sequence length by a factor of 4 (since the image is divided into fewer patches), which reduces attention cost by a factor of 16. The trade-off is loss of fine detail: patch size 4 models cannot represent high-frequency textures as precisely as patch size 2 models. Ming-Image and FLUX use patch size 2 at their native resolutions; some distilled variants use patch size 4 for speed.
- **Windowed attention:** Restricting attention to local windows reduces complexity to O(n · w) where w is the window size. This is used in some efficient transformer architectures but is not native to most open-weight DiTs. Implementing windowed attention as a modification requires retraining or fine-tuning, which is beyond the scope of a home-CPU build.
- **Resolution reduction:** The simplest mitigation is to generate at lower resolution. A 512×512 generation with patch size 2 has a sequence length of 65,536 tokens; a 256×256 generation has 16,384 tokens. The attention cost drops by a factor of 16, and the quality loss is partially recoverable through upscaling.

The harness's resolution axis is therefore not just a quality parameter. It is an attention-cost parameter. The `fastest_inference` objective will always favor lower resolutions; the `max_text_rendering_fidelity` objective will favor higher resolutions up to the point where attention cost makes generation impractical. The harness surfaces this trade-off explicitly rather than hiding it behind a single "best" recommendation.
