# Part IV: Building the Model — A Nano Banana-Class DiT for Home CPU

## Chapter 7: The Minimal Viable Architecture

### 7.1 Base Model Selection

The configuration that this book uses for its worked examples is Ming-Image 0.2 Design (6B) as the text-to-image generator, with Qwen-Image-Edit (20B, distilled GGUF) as the instruction-based editing adapter and Z-Image-Turbo (6B, GGUF) as the low-latency generation path. This is not the only viable configuration. It is the configuration that the Boy Scouts Harness identifies as the best balance of capability, quantization maturity, and memory footprint for a Tier 2 (16 GB) or Tier 3 (32 GB) system, and it is the configuration for which the most complete public tooling exists.

The choice of Ming-Image as the primary generator requires immediate qualification. Ming-Image 0.2's text encoder is Ling-mini-2.0, a 17B-parameter Mixture-of-Experts multimodal language model with a vision tower. At Q4_K_M, the text encoder alone occupies approximately 12 GB. This is larger than many entire diffusion pipelines. On a 16 GB system, the text encoder consumes nearly the entire memory budget before the DiT or VAE are loaded. The harness therefore treats Ming-Image as a Tier 3 (32 GB+) candidate at Q4_K_M and as a Tier 2 candidate only at Q3_K_M (9.69 GB for the text encoder), with the explicit warning that Q3_K_M quantization of a 17B MoE encoder degrades prompt adherence in ways that the harness measures and documents.

The alternative is to use a smaller text encoder. The Ming-Image architecture conditions a Z-Image-style S3-DiT through learnable query tokens and a direct hidden-state stream from the Ling-mini-2.0 encoder. The text encoder is not a plug-and-play CLIP replacement; it is a deeply integrated component of the conditioning pathway. Swapping in a smaller encoder requires retraining or fine-tuning the query-token interface, which is beyond the scope of a home-CPU build. The harness therefore treats the Ming-Image text encoder as a fixed cost: if the 9.69 GB Q3_K_M footprint exceeds the system's memory budget, Ming-Image is not a viable candidate for that hardware tier.

Z-Image-Turbo offers a more favorable memory profile because its text encoder is smaller. The exact encoder specification varies by distribution, but the community GGUF ecosystem has produced quantized variants that fit comfortably within a 16 GB budget. Z-Image-Turbo's weakness is text rendering fidelity: its aggressive distillation for sub-second inference on GPU means that its CPU latency advantage is less pronounced, and its typography is measurably worse than Ming-Image's at equivalent quantization. The harness scores both models against the max_text_rendering_fidelity and fastest_inference objectives and does not assume that one dominates the other.

Qwen-Image-Edit (20B) is the editing adapter. The full BF16 model is 40+ GB, which is far beyond any home-CPU budget. The community has produced distilled GGUF builds, including variants with Lightning acceleration LoRAs for 4-step and 8-step inference. At Q4_K_M, the distilled 20B model occupies approximately 11–12 GB. On a 32 GB system, this is feasible for editing tasks, though the memory headroom is thin. On a 16 GB system, Qwen-Image-Edit is not a viable candidate unless the quantization is pushed to Q2_K or Q3_K_M, and the harness flags those configurations as "quality risk—text editing fidelity degrades below acceptable thresholds."

FLUX.1 Kontext (12B) is the consistency alternative, but its license constraint is decisive for many builders. The FLUX [dev] models, including Kontext, are released under a non-commercial license that prohibits commercial use of the weights. Generated images may be used commercially, but the model itself may not be used to provide a commercial service or to train a competing model. The harness treats FLUX Kontext as a research and personal-use candidate and records the license restriction in every provenance manifest. Builders who require commercial licensing must use Ming-Image (MIT) or Qwen-Image-Edit (Apache 2.0) and accept the corresponding quality trade-offs.

### 7.2 Text Rendering Without a Gemini Backbone

The central challenge in replicating Nano Banana's text rendering on a home-CPU build is that Nano Banana's typography capability emerges from a multimodal language model that can reason about letterforms, spatial layout, and semantic content simultaneously. A 6B DiT with a quantized text encoder does not have this capability. It has a statistical prior over the appearance of text in images, learned from training data, and that prior degrades predictably under quantization.

The text rendering strategy for the home-CPU build therefore operates on three levels: prompt-level layout guidance, character-level conditioning where available, and post-generation OCR verification with selective regeneration.

**Prompt-level layout guidance** is the baseline. Ming-Image responds to prompts that specify text content, approximate position, and style. A prompt like "A minimalist poster with the word OPEN in bold sans-serif at the top center, above a photograph of a doorway" produces measurably better typography than "a poster with text." The harness's benchmark prompts include explicit layout instructions, and the OCR accuracy measurements are conditioned on the presence of such instructions. The empirical finding is that Ming-Image at Q4_K_M achieves acceptable OCR accuracy (character error rate below 5%) for short text strings at large sizes (36pt equivalent or larger) when the prompt specifies position and style. At smaller sizes or longer strings, the error rate rises sharply.

**Character-level conditioning** is not natively supported by Ming-Image in the way that it is by some research models. The Ming-Image architecture does not expose a character-level tokenizer or a font-conditioning input. What it does expose is an RGBA output channel: Ming-Image 0.2 generates images with an alpha channel, which means that text and design elements can be composited against transparent backgrounds. This is not the same as character-level control, but it enables a workflow in which the model generates text elements separately from background elements, and the compositing step preserves the text layer's integrity.

**Post-generation OCR verification** is the harness's quality gate. Every generated image that contains text is passed through Tesseract OCR (or PaddleOCR for non-Latin scripts), and the character error rate is recorded. If the error rate exceeds a threshold defined by the objective (typically 10% for body text, 2% for display text), the image is flagged for regeneration with a refined prompt. The regeneration loop is bounded: three attempts maximum, after which the image is marked as a text-rendering failure and the configuration is scored accordingly.

The harness's max_text_rendering_fidelity objective is designed around this three-level strategy. It does not ask "can the model render perfect text?" It asks "given a specified prompt template, an OCR threshold, and a bounded regeneration budget, what percentage of text-bearing images pass the quality gate?" This is a measurable, reproducible question, and it produces a ranking that is actionable.

### 7.3 Interleaved Generation via Prompt Chaining

Nano Banana's native interleaved generation maintains a thirteen-image context window and conditions each generation step on the encoded representations of all prior images. The home-CPU build cannot replicate this. What it can do is prompt chaining with explicit intermediate inspection: a sequence of DiT invocations in which each invocation receives the previous invocation's output as a reference image, and the prompt specifies the incremental change.

The mechanism is a pipeline, not a single model call. Consider a three-step edit sequence: "Generate a product shot of a red sneaker on a white background. Then change the background to a wooden floor. Then add a pricing tag in the lower right corner." The home-CPU pipeline executes this as:

1. **Step 1:** Text-to-image generation with Ming-Image (Q4_K_M). Output: image_1.png (red sneaker, white background).
2. **Inspection:** The pipeline loads image_1.png, computes a perceptual hash, and records it in the provenance manifest.
3. **Step 2:** Image-to-image editing with Qwen-Image-Edit (distilled GGUF, 4-step Lightning LoRA). Input: image_1.png + instruction "change the background to a wooden floor, preserve the sneaker." Output: image_2.png.
4. **Inspection:** The pipeline loads image_2.png, computes LPIPS against image_1.png in the unmasked (sneaker) region, and records the consistency score. If LPIPS exceeds a threshold (typically 0.15), the edit is flagged as inconsistent and the step is retried with a stronger preservation instruction.
5. **Step 3:** Image-to-image editing with Qwen-Image-Edit. Input: image_2.png + instruction "add a pricing tag reading '$89.99' in the lower right corner." Output: image_3.png.

The failure mode of this pipeline is error accumulation. Each step introduces quantization artifacts, and those artifacts compound across steps. The LPIPS consistency check in the inspection phase catches the most severe accumulations, but subtler degradations—softened edges, reduced contrast, color drift—pass through the checks and accumulate in the final output. The harness's max_editing_consistency objective quantifies this accumulation by performing fixed edit sequences on a reference image set and measuring LPIPS at each step.

The mitigation for error accumulation is latent seeding. When the editing model supports it, the pipeline initializes the latent representation of each step with a partially denoised latent from the previous step, rather than starting from pure noise. This preserves more of the previous image's structure and reduces the model's tendency to "hallucinate" changes in unedited regions. The harness benchmarks seeded and unseeded prompt chaining separately and records the consistency difference in its output.

The "poor man's interleaved generation" is not a substitute for Nano Banana's native capability. It is slower (three model calls instead of one), less consistent (no shared attention across the context window), and more fragile (each step is a potential failure point). But it is achievable on a home CPU, and the harness can measure exactly how far it falls short of the native behavior.

### 7.4 Layer Decomposition on CPU

Ming-Image's layer-decomposition capability is distributed as a separate checkpoint that shares the same backbone as the design model. The previous-generation model, Ming-Image 0.1 Design-Layer, separates design images into transparent layers. The 0.2 generation refines the decomposition down to character parts—wings, heads, arms, clothing, and props—providing assets for downstream editing and animation.

The layer-decomposition checkpoint is available in the community GGUF ecosystem, though the quantization coverage is less mature than for the base design model. The harness catalogs the available layer checkpoints and benchmarks them against the max_layer_count objective: the number of layers that achieve a mask IoU above 0.7 against human-annotated reference decompositions.

At Q4_K_M, the layer checkpoint produces usable decompositions for two to three layers on typical design images. At Q2_K or Q3_K_M, the decomposition collapses to one or two layers with soft edges and incomplete occlusion completion. The harness records this quality cliff explicitly: the bit-width at which layer count drops below two is the layer-decomposition floor for that hardware tier.

The output of the layer-decomposition step is a set of RGBA PNG files plus a SHA-256 provenance manifest. The manifest records the input image hash, the model checkpoint hash, the quantization type, the runtime version, and the hardware descriptor. This is the artifact that makes the decomposition reproducible and auditable. A layer decomposition without a provenance manifest is not a deliverable; it is an image.

The vectorization step—converting the layered raster output into editable SVG—is not native to Ming-Image. The harness treats vectorization as a post-processing task that uses a separate pipeline (typically potrace or a learned vectorization model) and records the vectorization tool and its version in the provenance manifest. The fidelity of the SVG relative to the raster source is measured by a path-similarity metric and reported alongside the layer-decomposition quality metrics.

---

## Chapter 8: The Editing Pipeline

### 8.1 Image-to-Image with Structural Preservation

The editing pipeline's core requirement is structural preservation: when the instruction says "change the background," the foreground object should remain recognizably the same, and when the instruction says "change the color of the shirt," the rest of the image should not shift. This is the capability that Nano Banana demonstrates most convincingly, and it is the capability that is hardest to replicate without a multimodal backbone.

The open-weight model that comes closest to Nano Banana's structural preservation is FLUX.1 Kontext. Its architecture is explicitly designed for instruction-based editing with character and style consistency across successive edits. The model card describes it as supporting "character consistency, style consistency, and precise text editing"—capabilities that align directly with the editing pipeline's requirements. The GGUF quantization is available from multiple sources, and the Q4_K_M variant is the recommended starting point for CPU inference.

The licensing constraint is decisive. FLUX Kontext dev is released under a non-commercial license. The harness records this in the provenance manifest and flags any configuration that uses FLUX Kontext as "non-commercial—explicit acknowledgment required." For builders who can accept this restriction, FLUX Kontext is the strongest editing candidate. For builders who cannot, Qwen-Image-Edit is the alternative, with the caveat that its structural preservation is measurably weaker at equivalent quantization.

The editing pipeline's quality gate for structural preservation is LPIPS in the unmasked region. When an edit instruction targets a specific region (the background, the pricing tag area), the pipeline computes LPIPS between the original and edited images outside that region. A low LPIPS score (below 0.15) indicates acceptable preservation; a high score indicates that the model altered regions it was not instructed to alter. The harness benchmarks this metric across models and quantization levels and reports the ranking per objective.

### 8.2 Inpainting on CPU

Inpainting is the mask-driven repair and replacement capability: the user provides an image and a binary mask, and the model regenerates the masked region according to a prompt while preserving the unmasked region. This is a narrower capability than instruction-based editing, but it is more reliable on CPU because the mask provides explicit spatial guidance that compensates for the model's weaker spatial reasoning.

The primary inpainting candidate is SDXL Inpainting at GGUF Q4_K_M. The GGUF quantization of stable-diffusion-xl-inpainting-1.0 is available from the gpustack repository and is compatible with stable-diffusion.cpp. At Q4_K_M, the model occupies approximately 2–3 GB and runs comfortably on a Tier 2 system.

The operational parameters for SDXL inpainting on CPU are well-established. The recommended settings include a mask blur of 4–8 pixels for edge blending, a denoising strength of 0.9 for detailed inpainting, and the "only masked" option to focus computation on the masked region. The harness records these parameters in the provenance manifest and benchmarks the quality-latency trade-off at different mask sizes and denoising strengths.

The limitation of SDXL inpainting is that it is a UNet-based model, not a DiT. Its structural preservation is weaker than FLUX Kontext's, and its text rendering is significantly worse. It is the right tool for removing an unwanted object from a photograph or repairing a damaged region, and the wrong tool for precise design editing or text replacement. The harness's task-adapter axis treats inpainting as a distinct task, with its own objective definitions and quality thresholds.

### 8.3 ControlNet for Spatial Constraints

ControlNet provides explicit spatial conditioning: pose skeletons, depth maps, canny edge maps, and other structural representations that constrain the generation process. This is the mechanism that allows the editing pipeline to preserve a character's pose across a scene change or to match the perspective of a reference photograph.

The CPU-viable ControlNet candidate is Z-Image-Turbo's Unified ControlNet. Unlike traditional pipelines where ControlNet is an external add-on, the Z-Image ControlNet integrates control layers directly into the transformer structure. This enables unified GGUF quantization: the entire merged architecture (base + control) can be quantized as a single model (e.g., Q4_K_M) and run efficiently on consumer hardware. The recommended ControlNet strength is 0.65–0.80, with a single patch covering Canny, HED, Depth, Pose, and MLSD.

The unified quantization is a significant engineering advantage for CPU inference. Traditional ControlNet architectures require loading a separate control encoder alongside the base model, which doubles the memory footprint. The unified Z-Image ControlNet loads as a single GGUF, and the control conditioning is applied within the transformer's forward pass rather than as a separate module. The harness benchmarks the unified ControlNet at Q4_K_M and Q5_K_M and records the quality difference against the full-precision control model.

The limitation of Z-Image-Turbo's ControlNet is that it is tied to the Z-Image architecture. It cannot be used with Ming-Image or FLUX Kontext without architectural modifications. The harness therefore treats ControlNet as a task-adapter axis specific to the Z-Image model family and does not assume that ControlNet results generalize across models.

### 8.4 The Editing Consistency Problem

Without Nano Banana's multimodal context, consistency across edits must be enforced through three mechanisms: latent seeding, reference-image conditioning, and manual mask discipline.

**Latent seeding** is the simplest mechanism. When performing a sequence of edits on the same image, the pipeline initializes each edit's latent representation with a partially denoised latent from the previous edit, rather than starting from noise. This preserves the previous image's structure and reduces the model's tendency to introduce spurious changes. The harness benchmarks seeded and unseeded editing and records the LPIPS consistency difference. The empirical finding is that latent seeding reduces consistency error by 20–40% for short edit sequences (2–3 steps) but has diminishing returns for longer sequences because the accumulated quantization artifacts dominate.

**Reference-image conditioning** uses mechanisms like IP-Adapter and FLUX Redux to provide the model with a reference image that it should preserve. IP-Adapter encodes the reference image into a set of embedding vectors that are cross-attended during generation, while Redux provides a native image-conditioning pathway for FLUX models. The weight assigned to the reference condition is critical: too low and the model ignores the reference; too high and the output becomes rigid and loses the flexibility to perform the requested edit. The community consensus for FLUX workflows is an IP-Adapter weight of 0.6–0.8 and a Redux weight of 0.4–0.6 when the two are used together.

**Manual mask discipline** is the fallback when automated consistency mechanisms fail. The pipeline allows the user to specify a mask for each edit step, and the model regenerates only the masked region while preserving the unmasked region exactly. This is the most reliable consistency mechanism, but it requires human effort and does not scale to fully automated workflows. The harness treats manual masking as a human-in-the-loop task adapter and records the mask IoU and the LPIPS in the unmasked region as quality metrics.

The editing consistency problem is the home-CPU build's most significant limitation relative to Nano Banana. Nano Banana's thirteen-image context window and multimodal attention allow it to maintain consistency across complex edit sequences without explicit masking or reference conditioning. The home-CPU build must use a combination of latent seeding, reference conditioning, and manual masking, and the harness's max_editing_consistency objective quantifies exactly how much consistency is lost relative to the native capability.
