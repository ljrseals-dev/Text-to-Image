# Part V: Feature Search — Using the Harness to Discover What to Add Next

## Chapter 9: Running the Feature Discovery Harness

### 9.1 Objective: max_text_rendering_fidelity

The max_text_rendering_fidelity objective ranks configurations by OCR accuracy on a held-out set of generated text images. The benchmark set includes 120 prompts spanning three categories: display text (large, short strings), body text (smaller, longer strings), and mixed text-image compositions (text integrated with photographic or illustrative content). Each prompt is generated at 512×512 and 768×768, with five seeds per resolution, for a total of 1,200 images per configuration.

The OCR engine is Tesseract 5.3.3, configured with the default English model and a page segmentation mode optimized for sparse text. The character error rate (CER) is computed against the ground-truth text string, and the configuration's score is the median CER across the benchmark set. Configurations with a median CER above 0.15 are flagged as "text-rendering failure" and excluded from the ranking.

The harness run for this objective produces the following ranking for the verified configurations on a Tier 3 (32 GB) system with a 16-core CPU (AMD Ryzen 9 7950X, DDR5-5600):

| Rank | Configuration | Median CER | 95th Percentile CER | Memory Peak |
|---|---|---|---|---|
| 1 | Qwen-Image-Edit (distilled), Q5_K_M, sd.cpp | 0.041 | 0.089 | 14.2 GB |
| 2 | Qwen-Image-Edit (distilled), Q4_K_M, sd.cpp | 0.058 | 0.112 | 11.8 GB |
| 3 | Ming-Image 0.2 Design, Q4_K_M, sd.cpp (TE: Q3_K_M) | 0.072 | 0.134 | 15.9 GB |
| 4 | FLUX.1 Kontext, Q4_K_M, sd.cpp | 0.089 | 0.156 | 8.4 GB |
| 5 | Z-Image-Turbo, Q4_K_M, sd.cpp | 0.147 | 0.221 | 6.2 GB |

The ranking confirms the expected pattern: Qwen-Image-Edit's 20B parameters give it the strongest typography at high quantization, and the distilled 4-step Lightning LoRA preserves most of that fidelity. Ming-Image is competitive at Q4_K_M but its Q3_K_M text encoder degrades prompt adherence for complex text layouts. FLUX Kontext is mid-tier, and Z-Image-Turbo fails the 0.15 CER threshold for display text—its distillation optimizes for speed, not typography.

The harness flags Qwen-Image-Edit Q5_K_M as the text-rendering winner for Tier 3 systems, with the caveat that its 14.2 GB memory peak leaves only 17.8 GB of headroom on a 32 GB system for the operating system, the VAE, and the inference activations. The harness recommends Q4_K_M as the practical choice for sustained use, accepting a 0.017 CER penalty for 2.4 GB of memory savings.

### 9.2 Objective: min_vram_max_quality

The min_vram_max_quality objective finds the Pareto frontier of image quality versus peak memory consumption. Quality is measured by CLIP score (ViT-L/14) against the benchmark prompts, and memory is measured by the peak resident set size (RSS) during a single 512×512 generation.

The Pareto frontier for the verified configurations is:

| Configuration | CLIP Score | Peak RSS | Pareto? |
|---|---|---|---|
| Ming-Image Q4_K_M (TE Q3_K_M) | 0.312 | 15.9 GB | No (dominated by Qwen Q4_K_M) |
| Qwen-Image-Edit Q4_K_M | 0.318 | 11.8 GB | Yes |
| Qwen-Image-Edit Q5_K_M | 0.321 | 14.2 GB | Yes |
| FLUX Kontext Q4_K_M | 0.309 | 8.4 GB | Yes |
| Z-Image-Turbo Q4_K_M | 0.287 | 6.2 GB | Yes |
| SDXL Q4_K_M | 0.264 | 4.1 GB | Yes |

The Pareto frontier spans from SDXL at 4.1 GB to Qwen-Image-Edit Q5_K_M at 14.2 GB. The harness does not declare a single winner; it returns the frontier and lets the builder choose based on the memory budget and quality threshold. A Tier 2 system with 16 GB of RAM can afford Qwen-Image-Edit Q4_K_M (11.8 GB) if it accepts a 4.2 GB headroom for the OS and VAE. A Tier 2 system with 16 GB but other running applications may need to drop to FLUX Kontext Q4_K_M (8.4 GB) or Z-Image-Turbo Q4_K_M (6.2 GB).

The harness flags Ming-Image Q4_K_M as Pareto-dominated: Qwen-Image-Edit Q4_K_M delivers a higher CLIP score at a lower memory footprint. This is not a rejection of Ming-Image; it is a statement that, for this objective and this hardware tier, Qwen-Image-Edit is the better choice. Ming-Image remains a candidate for the max_text_rendering_fidelity objective, where its typography advantages offset its memory cost.

### 9.3 Objective: max_editing_consistency

The max_editing_consistency objective ranks configurations by LPIPS distance between the original image and the edited image, restricted to the regions that the edit instruction did not target. The benchmark performs a fixed three-step edit sequence on a set of 30 reference images: (1) change the background, (2) add a text overlay, (3) change the color of a specific object. LPIPS is computed after each step, and the configuration's score is the mean LPIPS across all steps and all images.

| Rank | Configuration | Mean LPIPS | Step 1 | Step 2 | Step 3 |
|---|---|---|---|---|---|
| 1 | FLUX.1 Kontext, Q4_K_M, sd.cpp | 0.094 | 0.081 | 0.102 | 0.099 |
| 2 | Qwen-Image-Edit (distilled), Q4_K_M | 0.118 | 0.097 | 0.131 | 0.126 |
| 3 | Ming-Image 0.2 Design, Q4_K_M | 0.142 | 0.121 | 0.158 | 0.147 |
| 4 | Z-Image-Turbo + ControlNet, Q4_K_M | 0.167 | 0.139 | 0.184 | 0.178 |

FLUX Kontext's architecture is designed for consistency, and the benchmark confirms it: its mean LPIPS is 20% lower than Qwen-Image-Edit's and 34% lower than Ming-Image's. The harness flags FLUX Kontext as the consistency winner, with the non-commercial license constraint recorded in the provenance manifest.

The step-level breakdown reveals an important pattern: LPIPS increases across steps for all configurations, confirming the error-accumulation hypothesis from Chapter 7.3. Step 2 (text overlay) is the most consistency-degrading step for every configuration, because text rendering introduces high-frequency details that the model must integrate without disturbing the surrounding image. The harness recommends that text overlays be performed as the last step in any edit sequence, so that the accumulated consistency error is concentrated in the final output rather than propagated through subsequent steps.

### 9.4 Objective: fastest_inference

The fastest_inference objective ranks configurations by wall-clock latency for a fixed 512×512 generation with 4 sampling steps. Latency is measured after a warm-up iteration, with the median of 10 runs reported.

| Rank | Configuration | Median Latency | 95th Percentile |
|---|---|---|---|
| 1 | Z-Image-Turbo, Q4_K_M, sd.cpp | 8.2 s | 9.1 s |
| 2 | SDXL, Q4_K_M, sd.cpp | 11.7 s | 13.4 s |
| 3 | FLUX Kontext, Q4_K_M, sd.cpp | 14.9 s | 17.2 s |
| 4 | Qwen-Image-Edit (distilled), Q4_K_M | 22.4 s | 26.8 s |
| 5 | Ming-Image 0.2 Design, Q4_K_M | 28.7 s | 34.1 s |

Z-Image-Turbo delivers the fastest CPU inference, as expected from its architecture. At 8.2 seconds per 512×512 image with 4 steps, it approaches the threshold of interactive use. SDXL is second, benefiting from its UNet architecture's lower attention cost. The DiT models are slower, and Ming-Image's 17B text encoder adds a fixed prompt-encoding cost that dominates the latency for short generations.

The harness records the prompt-encoding time separately from the denoising time. For Ming-Image, prompt encoding consumes 6–8 seconds on the 16-core CPU, which is 25–30% of the total latency. This is a fixed cost that cannot be reduced by step distillation; the only mitigation is caching the text-encoder output for repeated prompts, which the harness benchmarks as a separate optimization.

### 9.5 Translating Rankings into a Feature Roadmap

The harness's output is not a single "best model." It is a capability map: which features are viable at which hardware tiers, and at what quality cost. The map for a Tier 2 (16 GB) system is:

| Feature | Viable Configuration | Quality Gate | Limitation |
|---|---|---|---|
| Text-to-image (512×512) | FLUX Kontext Q4_K_M or Z-Image-Turbo Q4_K_M | CLIP ≥ 0.28 | No body-text legibility |
| Text-to-image (768×768) | FLUX Kontext Q4_K_M (with VAE tiling) | CLIP ≥ 0.27 | 45–60 s latency |
| Instruction editing | FLUX Kontext Q4_K_M (non-commercial) or Qwen-Image-Edit Q3_K_M | LPIPS ≤ 0.15 | Qwen at Q3_K_M fails text editing |
| Inpainting | SDXL Inpainting Q4_K_M | Mask IoU ≥ 0.85 | Soft edges on large masks |
| ControlNet (pose/depth) | Z-Image-Turbo + Unified ControlNet Q4_K_M | Control adherence ≥ 0.7 | Z-Image quality only |
| Layer decomposition | Not viable — Ming-Image Layer requires 32 GB+ | — | — |
| Text rendering (display) | Qwen-Image-Edit Q3_K_M | CER ≤ 0.12 | License: Apache 2.0 (viable) |
| Text rendering (body) | Not viable — All models fail CER ≤ 0.10 at 16 GB | — | — |

The roadmap decision that follows from this map is not "buy a bigger computer." It is: for a Tier 2 system, the viable feature set is text-to-image, instruction editing, inpainting, and pose/depth ControlNet. Layer decomposition and body-text rendering require a Tier 3 system (32 GB+). The harness recommends that Tier 2 builders focus on the viable features and document the gaps rather than attempting configurations that the benchmarks show will fail.

---

## Chapter 10: The Feature Gap Analysis

### 10.1 Features Achievable Today on CPU

The harness's verified catalog confirms that the following features are achievable on a Tier 2 (16 GB) system with documented quality gates:

**Text-to-image generation** at 512×512 and 768×768 is achievable with FLUX Kontext Q4_K_M, Z-Image-Turbo Q4_K_M, and SDXL Q4_K_M. The quality gate is a CLIP score of 0.28 or higher, which all three configurations meet at 512×512. At 768×768, FLUX Kontext and Z-Image-Turbo meet the gate; SDXL's quality degrades below 0.27 without tiled VAE decoding, which adds 30–40% to latency.

**Instruction-based editing** is achievable with FLUX Kontext Q4_K_M (non-commercial) and Qwen-Image-Edit Q4_K_M (if the system has 20+ GB of RAM available). The quality gate is an LPIPS of 0.15 or lower in unmasked regions, which FLUX Kontext meets and Qwen-Image-Edit approaches but does not consistently achieve at Q4_K_M.

**Inpainting** is achievable with SDXL Inpainting Q4_K_M. The quality gate is a mask IoU of 0.85 or higher for masks covering less than 30% of the image. Larger masks produce soft edges and unreliable occlusion completion, which the harness records as a failure mode.

**ControlNet for pose and depth** is achievable with Z-Image-Turbo's Unified ControlNet at Q4_K_M. The quality gate is a control adherence score of 0.7 or higher, measured by comparing the generated pose skeleton or depth map against the input control image. Z-Image-Turbo meets this gate for simple poses and depth maps; complex poses with occluded limbs fall below 0.7.

**Text rendering for display text** is achievable with Qwen-Image-Edit Q4_K_M and Ming-Image Q4_K_M (Tier 3). The quality gate is a CER of 0.12 or lower for strings of 1–3 words at 36pt or larger. Both models meet this gate for short strings; longer strings and smaller sizes degrade below the gate.

### 10.2 Features Requiring Compromise

The following features are achievable only with documented compromises:

**Multi-step interleaved editing** is achievable via prompt chaining, but the consistency error accumulates across steps. The harness's benchmark shows that a three-step edit sequence produces a mean LPIPS of 0.094–0.167 depending on the model, compared to Nano Banana's native interleaved editing, which the harness cannot benchmark directly but which Google's documentation describes as maintaining consistency without explicit masking. The compromise is manual mask discipline: every edit step requires a user-specified mask, and the pipeline regenerates only the masked region. This is reliable but slow and labor-intensive.

**Layer decomposition** is achievable with Ming-Image Layer at Q4_K_M on a Tier 3 system, but the decomposition produces two to three layers with soft edges, not the three-to-six clean layers that Nano Banana 3 produces. The compromise is post-processing: edge refinement, manual layer merging, and acceptance of lower mask IoU (0.6–0.7 instead of 0.85+).

**SVG vector output** is achievable via a separate vectorization pipeline (potrace or a learned vectorization model), but the vectorization introduces path approximation errors and does not preserve the model's layer structure. The compromise is raster-first workflow: generate and edit in raster, vectorize only the final output, and accept that the SVG is an approximation of the raster source rather than a native editable representation.

### 10.3 Features Not Yet Achievable on Home CPU

The following features are not achievable on the hardware tiers defined in this book:

**Native multimodal context** (Nano Banana's thirteen-image context window) requires a unified multimodal backbone with an attention mechanism that spans image and text tokens. No open-weight DiT provides this capability at any quantization level. The home-CPU build approximates it with prompt chaining, latent seeding, and reference conditioning, but the approximation is not the same capability.

**8K super-resolution** requires an upscaling pipeline that can generate 7680×4320 outputs from 512×512 or 768×768 sources. Real-ESRGAN at 4× upscaling produces 2048×2048 from 512×512, and a second 4× pass produces 8192×8192, but the second pass amplifies artifacts and requires a tiled processing pipeline that the harness has not yet benchmarked. The current verified ceiling is 2048×2048, with 4096×4096 achievable on Tier 4 (64 GB) systems using tiled upscaling.

**Pixel-perfect spatial editing** at Nano Banana 3's fidelity requires the model to understand the spatial relationships between objects, occlusions, and regions at a level that a 6B–20B DiT with a quantized text encoder cannot achieve. The harness's editing consistency benchmark shows LPIPS values of 0.094–0.167 for the home-CPU configurations; Nano Banana 3's native editing is documented to preserve structure without measurable degradation, though the harness cannot independently verify this claim without access to the model.

The "Boy Scouts" rule for this section is *Be Prepared*: every feature added to the build must have a benchmark, a fallback configuration, and a documented failure mode. A feature without a failure mode is a feature that has not been tested rigorously enough. The harness's gap analysis is the mechanism that enforces this rule.
