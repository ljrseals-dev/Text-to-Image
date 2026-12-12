# Part I: The Target Architecture — What Makes Nano Banana Different

## Chapter 1: Deconstructing Nano Banana

### 1.1 Native and Interleaved Generation: The Core Paradigm

Nano Banana did not arrive as an incremental improvement to existing text-to-image models. It arrived as a different kind of system altogether—one that treats image generation as a conversation rather than a transaction. The distinction matters enormously for anyone attempting to build something comparable on consumer hardware, because it determines what you are actually trying to replicate.

Traditional diffusion pipelines operate in a single shot: you supply a prompt, the model denoises a latent representation, a VAE decodes it into pixels, and the interaction ends. If the result is wrong, you rewrite the prompt and start over. The model has no memory of what it produced, no ability to inspect its own output, and no mechanism for refinement beyond the blunt instrument of prompt engineering. Nano Banana's core insight was to collapse this pipeline into a multi-turn exchange in which the model can "view" what it has already generated and make decisions about what to change next.

This is what "native and interleaved generation" means in practice. The model decomposes a complex prompt into a sequence of intermediate states. It generates an image, inspects it (conceptually, through its multimodal encoding), and then generates a substantially different output conditioned on both the original instruction and the intermediate image. A request like "Make this product shot look like it was taken outdoors at golden hour, then add a pricing tag in the lower right corner" becomes two or more distinct generation steps, each informed by the previous one.

The architectural consequence is that the model must maintain image context across generation calls. This is not a post-processing trick or a prompt-chaining workaround. It is a first-class capability built into the model's inference graph. Nano Banana's access to prior images—up to thirteen in a single conversation context—is the mechanism that enables this behavior. Without that context window, interleaved generation collapses into a series of disconnected requests with no shared state.

For the home-CPU builder, this is the first hard constraint to confront. A 6B-parameter DiT operating on a consumer processor has neither the memory capacity nor the attention budget to maintain a thirteen-image context window alongside its generation state. The "poor man's interleaved generation" described later in this book—prompt chaining with explicit intermediate inspection—is not a substitute for native interleaved generation. It is a degradation of the capability into something that fits within the resource envelope. Understanding that degradation, and documenting its failure modes, is the difference between engineering and wishful thinking.

### 1.2 Multimodal Context as a First-Class Citizen

The reason Nano Banana can "see" its previous outputs is that its backbone is a multimodal large language model. Gemini 3.6 Flash, the foundation model beneath Nano Banana 3, processes images and text in a unified token space. When the model receives an instruction to modify a previously generated image, that image is encoded into the same representational space as the text instruction. The model does not need a separate vision encoder bolted onto a diffusion denoiser; vision and language are native modalities of the same system.

This architectural choice has consequences that ripple through every capability Nano Banana demonstrates. Character consistency across edits is not enforced by a separate IP-Adapter or reference-image conditioning module. It emerges from the fact that the model can compare the current generation state against the encoded representation of the original character. Spatial reasoning—understanding that a frog's material can be changed without altering the surrounding scene—is not a segmentation mask applied post hoc. It is the model attending to the relevant region of its visual context and generating a localized change while preserving the rest.

The practical lesson for the home-CPU builder is that multimodal context is not a feature you can add to a diffusion transformer after the fact. It is a property of the backbone architecture. A 6B DiT with a CLIP text encoder and a VAE decoder does not have a mechanism for storing and retrieving image representations across generation calls. You can approximate the behavior with latent seeding, reference-image conditioning through mechanisms like IP-Adapter, and manual mask discipline, but you are building a scaffold around a capability that the architecture does not natively support.

This is not a reason to abandon the project. It is a reason to be precise about what you are building. A home-CPU Nano Banana-class system is not a Gemini competitor. It is a capability-targeted pipeline that achieves specific Nano Banana behaviors—text-to-image generation, instruction-based editing, layer decomposition—through different architectural means, with documented trade-offs.

### 1.3 The Text Rendering Obsession

The most counterintuitive fact about Nano Banana's development is that its strongest capability emerged from what the team internally treated as a side obsession. Koshik, a researcher on the Gemini team, spent years focused on a problem that much of the field considered marginal: making AI-generated images render text accurately. While other teams optimized for photorealism, artistic style, or prompt adherence, Koshik treated typography fidelity as the central problem.

The insight that justified this obsession is that text rendering is a proxy metric for overall model capability. Text is highly structured visual information. To render a word correctly, the model must understand the precise shape of each letter, control high-frequency details at the pixel level, maintain spatial relationships between characters, and preserve consistency across the entire word or phrase. A model that can render "OPEN" in a specific font at a specific size in a specific location on a generated storefront sign has demonstrated a level of spatial and structural control that generalizes to other fine-grained generation tasks.

Nano Banana's text rendering capability is not a specialized module. It is the visible surface of a deeper representational competence. When the model generates legible text, it is demonstrating that its internal representations capture the structural regularities of written language—not just the statistical co-occurrence of pixels that happen to look like letters.

For the home-CPU builder, text rendering is simultaneously the most valuable target and the most fragile capability. Open-weight models like Ming-Image 0.2 Design have made significant progress in typography fidelity, but they achieve it through different means than Nano Banana's multimodal backbone. Ming-Image's text rendering is a property of its training data and architecture, not of a Gemini-scale language model reasoning about typography. At lower quantization levels, this capability degrades disproportionately: the high-frequency details that make letters legible are the first casualties of aggressive weight compression. A Q4 quantized Ming-Image model may generate beautiful compositions with text that is almost, but not quite, readable—a failure mode that is far more frustrating than obvious gibberish.

### 1.4 Nano Banana 3's Layer Decomposition

The release of Nano Banana 3 in late 2026 introduced a capability that reframed the entire conversation about what an image model can produce: native layer decomposition. A single flattened image—whether generated by the model or uploaded by a user—can be decomposed into three to six independent transparent PNG layers. Occluded regions are automatically completed. Text, objects, and backgrounds become separately editable. The output can be exported as an editable SVG with live text and scene-aware effects.

This is not simply a convenience feature for designers. It is a statement about the model's spatial understanding. To decompose an image into layers, the model must infer object boundaries, understand occlusion relationships, reconstruct hidden regions, and maintain semantic coherence across the decomposition. A model that can perform this operation has demonstrated a form of scene comprehension that goes far beyond pattern matching.

The home-CPU replication of layer decomposition is possible but constrained. Ming-Image 0.1 Design-Layer demonstrated that a 6B DiT can perform layer separation, and the 0.2 generation refines the capability to the level of character parts—wings, heads, arms, clothing, and props. But the quality of decomposition at Q4 quantization is not the quality of Nano Banana 3 at full precision on Gemini infrastructure. Edges soften, occlusion completion becomes less reliable, and the number of usable layers shrinks. The harness methodology described in Part II exists precisely to quantify these degradations and to determine which layer-decomposition objectives are achievable at which hardware tiers.

### 1.5 The Gemini Backbone Problem

Nano Banana 3 is built on Gemini 3.6 Flash, with some extended capabilities supported by Gemini 4 Hydrogen. This is not a minor implementation detail. It is the single largest gap between what Google has built and what can be built on a consumer CPU. Gemini 3.6 Flash is a multimodal large language model with hundreds of billions of parameters, trained on a corpus that includes not just images and text but the relationships between them at a scale that no open-weight model has matched.

The critical analytical task for the home-CPU builder is to separate which Nano Banana capabilities are model-architecture-dependent from which are scale-dependent. Interleaved generation with a thirteen-image context window is architecture-dependent: it requires a unified multimodal token space and an attention mechanism capable of attending across that context. Text rendering at high fidelity, by contrast, is partially scale-dependent: it benefits enormously from a large, capable backbone, but it is also achievable—at lower fidelity—by smaller models with the right training data and architectural inductive biases.

Layer decomposition sits somewhere in between. The spatial reasoning required to infer object boundaries and complete occluded regions is architecture-dependent in the sense that it requires a model trained to represent scenes as compositions of objects. But it does not require a hundred-billion-parameter language model. Ming-Image's 6B layer checkpoint demonstrates that a diffusion transformer can learn this capability at a scale that fits within a consumer memory budget.

The home-CPU build therefore targets a specific subset of Nano Banana's capability set: text-to-image generation with acceptable typography fidelity, instruction-based editing with structural preservation, and layer decomposition at reduced quality. It does not target native multimodal context, eight-thousand-pixel super-resolution, or pixel-perfect spatial editing at Nano Banana 3's fidelity. Those capabilities are scale-dependent and backbone-dependent in ways that no amount of engineering on a consumer processor can overcome.

What the home-CPU build does offer is something Nano Banana does not: complete offline operation, full provenance over every weight and quantization decision, and the ability to benchmark and document every claim. That is the trade. It is a real trade, not a consolation prize, and the rest of this book is about executing it with discipline.

---

## Chapter 2: Diffusion Transformers (DiT) as the Foundation

### 2.1 From UNet to Transformer

The architectural history of image generation models is a story of successive replacements of inductive biases with learned representations. UNet-based diffusion models, which dominated the field from 2020 through 2023, encode a strong prior about the spatial structure of images: convolutional layers process local neighborhoods, skip connections preserve high-frequency detail across scales, and the encoder-decoder topology mirrors the multi-resolution nature of visual perception. These priors made UNets data-efficient and trainable at moderate scale.

Diffusion Transformers (DiTs) discard most of these priors. A DiT processes an image as a sequence of patches, applies standard transformer blocks with self-attention and feed-forward layers, and learns the spatial relationships that convolutional architectures take for granted. The trade is explicit: DiTs require more data and more compute to train, but they scale more gracefully and can represent more complex, global dependencies.

For editing tasks, the DiT architecture offers a decisive advantage over UNets: attention across the full sequence of image patches allows the model to relate distant regions of the image to each other and to the conditioning signal. When FLUX Kontext preserves a character's appearance across successive edits, it is leveraging the transformer's ability to attend to the encoded representation of the original character while generating a new scene. A UNet's convolutional inductive bias makes this kind of long-range consistency harder to achieve without explicit architectural additions like cross-attention to reference embeddings.

The DiT models relevant to a home-CPU build span a wide range of parameter counts. Ming-Image 0.2 Design is a 6B model focused on design and typography applications. FLUX.1 Kontext is a 12B model designed for instruction-based editing with character and style consistency. Qwen-Image-Edit is a 20B model that prioritizes precision text editing. Z-Image-Turbo is a 6B model optimized for sub-second inference. The harness methodology treats these as candidates along a parameter-count axis, each with its own quantization behavior and quality-memory trade-off.

The choice of DiT over UNet is not merely a preference for newer architecture. It is a bet that the capabilities Nano Banana demonstrated—instruction following, structural preservation, spatial reasoning—are more naturally expressed in a transformer backbone than in a convolutional one. That bet has been validated by the open-weight ecosystem: every model that approaches Nano Banana-style editing is a DiT, not a UNet.

### 2.2 The RiT Insight: Representation-Space Diffusion

The Representation Image Transformer (RiT) represents a different point in the design space of diffusion transformers—one that is particularly relevant to CPU-constrained inference. RiT does not denoise in pixel space or in the latent space of a VAE. It denoises in the feature space of a frozen DINOv2 model, using x-prediction rather than the standard noise-prediction objective, and augments the diffusion process with dimension-aware noise scheduling and joint [CLS]-patch modeling.

The architectural insight behind RiT is that the frozen DINOv2 features already encode a rich, semantically structured representation of images. Denoising in this representation space means that the diffusion transformer operates on features that are already organized around objects, textures, and spatial relationships, rather than on raw pixels or VAE latents that must learn these structures from scratch. The result is efficient diffusion: fewer parameters, faster sampling, and competitive image quality because the representation space does much of the heavy lifting that a larger model would otherwise have to learn.

For a home-CPU build, the appeal of RiT is that it suggests a path to high-quality generation with a smaller backbone. A representation-space diffusion model does not need to learn the low-level statistics of pixels because those statistics are already captured by the frozen DINOv2 encoder. The diffusion transformer can focus its capacity on the high-level compositional and semantic decisions that define image quality. This is precisely the kind of architectural efficiency that CPU inference demands.

The caveat is that RiT is a research direction, not a production-ready model with the ecosystem support of Ming-Image or FLUX. The home-CPU builder who wants to use RiT today must be prepared to implement the training and inference pipeline from the paper, which is a substantially larger undertaking than quantizing an existing checkpoint. The harness methodology should therefore treat RiT as a research frontier—a configuration to be cataloged and monitored, but not yet a reliable component of a production build. If RiT or a RiT-derived model matures into a well-supported open-weight release, it immediately becomes a high-priority candidate for the CPU-viable architecture described in Part IV.

### 2.3 Candidate DiT Models for Editing

The open-weight ecosystem has, by the time of this writing, produced several DiT models that are credible candidates for a Nano Banana-class home-CPU build. Each occupies a different point in the trade-off space between parameter count, quantization behavior, editing capability, and ecosystem maturity.

**Ming-Image 0.2 Design (6B)** is the primary candidate for text-to-image generation and layer decomposition. Ant Group's model is explicitly optimized for design applications—e-commerce product images, interface mockups, spatial renderings—and its text rendering capability is competitive at the 6B scale. Critically for CPU inference, Ming-Image has a mature GGUF quantization ecosystem with Q2 through Q8 variants available. The 6B parameter count means that at Q4_K_M, the model occupies approximately 3.5–4 GB of memory, which is within the budget of a 16 GB consumer system once the text encoder and VAE are accounted for. The layer-decomposition checkpoint (Ming-Image Layer) is a separate model that shares the same backbone and can be quantized with the same toolchain.

**Qwen-Image-Edit (20B)** is the precision-editing candidate. Its larger parameter count gives it an advantage in text editing tasks that require preserving font, size, and style while changing content—a capability that demands fine-grained control over the generation process. At 20B parameters, however, quantization becomes a harder problem. Q8 quantization preserves quality but requires approximately 20 GB of memory, which exceeds the budget of most consumer systems. Q4 quantization brings the model to roughly 10–11 GB, which is feasible on a 32 GB system but leaves little headroom for the text encoder, VAE, and inference activations. Qwen-Image-Edit is therefore a Tier 3 (32 GB+) candidate, not a Tier 2 (16 GB) one.

**FLUX.1 Kontext (12B)** is the consistency candidate. Its architecture is explicitly designed for instruction-based editing with character and style preservation across successive edits—the closest open-weight approximation to Nano Banana's interleaved editing behavior. The 12B parameter count sits between Ming-Image and Qwen, and the GGUF ecosystem is reasonably mature. The license is the critical constraint: FLUX.1 Kontext dev is released under a non-commercial license, which means that any use of the model in a commercial context requires explicit acknowledgment and, depending on the jurisdiction, potentially a separate licensing arrangement. The harness methodology treats license compliance as a first-class constraint, not an afterthought.

**Z-Image-Turbo (6B)** is the speed candidate. Its architecture is optimized for sub-second inference at full precision on GPU, and even on CPU it offers the best latency profile of the candidates considered here. The trade is quality: Z-Image-Turbo's aggressive distillation for speed means that its text rendering and fine-detail fidelity are lower than Ming-Image's at equivalent quantization. It is the right choice for applications where latency dominates the objective function, and the wrong choice for applications where typography or editing precision is the primary requirement.

### 2.4 What a Home-CPU Build Must Sacrifice

The trade-off matrix below makes the sacrifices explicit. The "Minimum Viable" column represents the lowest configuration that can deliver a recognizable version of the capability. The "Recommended" column represents the configuration that the harness methodology identifies as the best balance of quality and resource consumption for a Tier 2 (16 GB) or Tier 3 (32 GB) system. The "Nano Banana 3 Reference" column is not a target—it is a reference point that quantifies the gap.

| Sacrifice | Minimum Viable | Recommended | Nano Banana 3 Reference |
|---|---|---|---|
| Parameter count | 6B (Ming-Image) | 12B (FLUX Kontext) | ~100B+ (Gemini 3.6 Flash) |
| Context window | 1 image (no interleaving) | 2–3 images (chained) | 13 images |
| Sampling steps | 4–6 (distilled) | 8–12 | 12+ |
| Resolution | 512×512 | 768×768 | 1024×1024+ (8K upscaled) |
| Text encoder | CLIP-L only (Q4) | CLIP-L + T5 (Q4) | Gemini multimodal backbone |
| Layer decomposition | 2 layers (Ming Layer Q4) | 3–4 layers (Ming Layer Q8) | 3–6 layers, native SVG |
| Text rendering | Legible at large sizes | Legible at body sizes | Pixel-perfect typography |
| Editing precision | Structural preservation | Instruction-based editing | Pixel-level spatial editing |

The matrix is not a counsel of despair. It is a specification. Every row represents a decision that the harness methodology can evaluate: Which minimum-viable configuration satisfies the objective? What is the cost of moving from minimum to recommended? Where does the recommended configuration still fail against the Nano Banana reference, and is that failure acceptable for the target application?

The answer to the last question depends on the application. A home-CPU system for generating social media graphics at 768×768 with body-text legibility is achievable today. A home-CPU system for producing print-ready 8K layered SVG designs at Nano Banana 3's fidelity is not. The engineering discipline lies in knowing which is which, and in documenting the boundary.
