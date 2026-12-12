# Part II: The Boy Scouts Harness — A Methodology for Systematic Feature Discovery

## Chapter 3: Harness Design Principles

### 3.1 The Search Space as a Cartesian Product

The Boy Scouts Harness is not a model. It is not a pipeline. It is a search methodology—a disciplined way of enumerating, evaluating, and ranking the configurations that constitute a home-CPU image generation system. Its foundational abstraction is the search space as a Cartesian product of independent axes.

The five axes that define the harness's search space are:

- **Model_Family:** The set of DiT backbones under consideration—Ming-Image 0.2 Design, Ming-Image Layer, Qwen-Image-Edit, FLUX.1 Kontext, Z-Image-Turbo, SDXL, and any additional candidates that enter the catalog.
- **Task_Adapter:** The set of task-specific modules and conditioning mechanisms—text-to-image (no adapter), instruction-based editing (IP-Adapter, Redux, or native editing conditioning), inpainting (mask conditioning), ControlNet (pose, depth, canny), and layer decomposition (Ming Layer checkpoint).
- **Quantization:** The set of quantization schemes and bit-widths—GGUF Q2_K, Q3_K_M, Q4_0, Q4_K_M, Q5_K_M, Q6_K, Q8_0; W4A8, W8A8; and full-precision BF16 where memory permits. The quantization axis also includes the text encoder and VAE quantization, which are treated as separate dimensions within the configuration tuple.
- **Runtime:** The set of inference engines and acceleration stacks—llama.cpp (for GGUF models), PyTorch with torch.compile and SDPA, Intel Extension for PyTorch (IPEX), OpenVINO, and ncnn (for restoration models).
- **Hardware_Tier:** The set of target hardware configurations—Tier 1 (8 GB RAM, 4–6 CPU cores), Tier 2 (16 GB RAM, 8–12 CPU cores), Tier 3 (32 GB RAM, 16+ CPU cores), and Tier 4 (64 GB RAM, 24+ CPU cores). Each tier is further specified by CPU generation (AVX-512 support, AMX availability), memory bandwidth, and storage type.

The Cartesian product of these axes defines the full search space. A single configuration is a tuple: (Model, Task, Quant, Runtime, Hardware). The harness enumerates this space exhaustively—or, more precisely, it enumerates the subset that is physically realizable given licensing constraints, quantization availability, and runtime compatibility. The pruning of unrealizable configurations is itself a documented process, recorded in the harness's output so that the search is reproducible.

The power of the Cartesian product formulation is that it prevents the most common failure mode in systems engineering: premature convergence on a single configuration. Without explicit enumeration, a builder might assume that Ming-Image Q4 on llama.cpp is the only viable option and never discover that FLUX Kontext Q4 on the same runtime delivers better editing consistency at the cost of a larger memory footprint. The harness forces the comparison.

### 3.2 Named Objectives, Not Vague Goals

Every harness run must target a measurable, named objective. "Find the best model" is not an objective; it is an invitation to confirmation bias. "Maximize text rendering fidelity subject to a 16 GB memory ceiling" is an objective. The difference is that the second can be evaluated mechanically, ranked across configurations, and audited for reproducibility.

The harness defines a library of standard objectives, each with a metric and a direction:

- **max_text_rendering_fidelity:** Rank configurations by OCR accuracy on a held-out set of generated text images. The OCR engine (Tesseract or PaddleOCR) is specified in the objective definition, along with the character-error-rate threshold that constitutes "success."
- **min_vram_max_quality:** Find the Pareto frontier of image quality (measured by CLIP score against reference captions) versus peak memory consumption. This objective does not return a single winner; it returns the set of configurations that are not dominated by any other configuration on both dimensions.
- **max_editing_consistency:** Rank configurations by LPIPS distance between the original image and the edited image, restricted to the regions that the edit instruction did not target. Lower LPIPS in unmasked regions indicates better structural preservation.
- **fastest_inference:** Rank configurations by wall-clock latency for a fixed resolution (typically 512×512) and step count (typically 4 or 8). Latency is measured on the specified hardware tier, with warm-up iterations excluded.
- **max_layer_count:** For layer-decomposition configurations, rank by the number of layers that achieve a mask IoU above a threshold (typically 0.7) against human-annotated reference decompositions. This objective is only applicable to models that support layer output.
- **min_license_risk:** Rank configurations by the restrictiveness of their licenses, with permissive licenses (MIT, Apache 2.0) ranked above non-commercial licenses and proprietary weights. This objective is typically used as a constraint rather than a primary ranking dimension, but it can be the primary objective when the build is intended for commercial use.

The named-objective discipline ensures that every harness run produces an actionable result. The output is not "here are some models we tried." It is "under objective X, these configurations rank in this order, with these measured values, on this hardware." That is engineering.

### 3.3 Cost-Bounded Exploration

Exploration without bounds is not engineering; it is curiosity. The harness enforces a cost ceiling on every run. Cost is measured in three currencies: wall-clock time, energy consumption (estimated from CPU TDP and runtime), and opportunity cost (the human hours required to configure and monitor the run).

Before a run begins, the harness estimates the cost of evaluating each configuration in the pruned search space. The estimation model is simple but conservative: it assumes the worst-case latency for the runtime and hardware tier, multiplies by the number of benchmark prompts, and adds a fixed overhead for model loading, compilation (for torch.compile), and quantization. If the estimated cost exceeds the ceiling, the harness either reduces the search space (by pruning configurations that are unlikely to be competitive based on prior runs) or requires explicit authorization to proceed.

The cost ceiling is not a limit on ambition. It is a limit on waste. The home-CPU builder's most scarce resource is not RAM or CPU cycles; it is the time and attention required to run benchmarks, interpret results, and make decisions. A harness run that consumes forty hours of wall-clock time to evaluate configurations that could have been eliminated by a five-minute preliminary check is a failure of methodology, not a demonstration of rigor.

### 3.4 Provenance by Default

Every configuration tested by the harness must record a complete provenance manifest. The manifest includes:

- The SHA-256 hash of every model weight file, including the DiT backbone, text encoder, VAE, and any task adapters.
- The model card URL and the license identifier (SPDX format where possible).
- The quantization source: whether the quantized model was downloaded from a trusted repository or produced locally from a native checkpoint, and if locally produced, the exact quantization command and tool version.
- The runtime version: llama.cpp commit hash, PyTorch version, torch.compile backend, IPEX version, OpenVINO version.
- The hardware descriptor: CPU model, core count, AVX-512/AMX support, RAM type and speed (DDR4-3200, DDR5-5600, etc.), memory bandwidth (measured or manufacturer-specified), and storage type.
- The inference parameters: resolution, step count, scheduler, guidance scale, seed, and any adapter-specific parameters.

The provenance manifest is not optional metadata. It is the record that makes a benchmark reproducible. A benchmark result without a provenance manifest is an anecdote. The harness refuses to record a result without one.

The GGUF provenance problem deserves special emphasis. When a model is downloaded as an already-quantized GGUF, the lineage back to the native checkpoint is often lost. The quantizer may have used a different base precision (FP16 vs. BF16), a different quantization tool version, or a different calibration dataset for methods that require calibration. The harness treats downloaded GGUFs as "unverified provenance" and recommends, wherever feasible, requantizing from the native checkpoint using a pinned tool version. When requantization is not feasible—because the native checkpoint is too large to download or store—the manifest records the GGUF source URL and the download date, and the benchmark result is tagged with a provenance confidence level.

---

## Chapter 4: Operating the Harness

### 4.1 Phase 1 — Verified Cataloging

The first phase of a harness run is the construction of a verified catalog. This is not a literature review; it is a structured, web-search-driven population of the search space with verified facts about each candidate configuration.

For each model family in the catalog, the harness verifies:

- **Model card existence and completeness:** The Hugging Face or ModelScope model card must specify the parameter count, architecture, training data (at least at a high level), and intended use.
- **License terms:** The license must be identified and classified. MIT and Apache 2.0 are permissive. FLUX Kontext dev's non-commercial license is restrictive. Some models have custom licenses that require legal review.
- **Quantization availability:** Which quantization formats are publicly available, from which repositories, and at which bit-widths. The harness records both the availability and the source reputation (official model repository vs. third-party quantizer).
- **Community VRAM reports:** For GPU inference, community-reported VRAM consumption provides a sanity check on the model's memory requirements. For CPU inference, the analogous data is RAM consumption, which is less commonly reported but can be estimated from parameter count and quantization bit-width.
- **Known failure modes:** Forum posts, GitHub issues, and benchmark reports that document quality degradation at specific quantization levels, runtime incompatibilities, or licensing conflicts.

The output of Phase 1 is a structured catalog—a table in which each row is a verified configuration and each column is a property relevant to the search objectives. The catalog is not exhaustive; it is a curated subset of the search space that has passed the verification gate. Configurations that cannot be verified (because the model card is missing, the license is ambiguous, or the quantization does not exist) are flagged as "unverified" and excluded from Phase 2 unless the builder explicitly requests their inclusion.

### 4.2 Phase 2 — Combinatorial Scoring

Phase 2 takes the verified catalog and scores each configuration against the named objectives. The scoring is mechanical where possible and expert-judged where necessary.

For **max_text_rendering_fidelity**, the harness generates a set of benchmark images with known text content, runs OCR on each image, and computes character error rate (CER). The OCR engine and its version are recorded in the provenance manifest. The result is a CER value per configuration. The ranking is ascending by CER (lower is better).

For **min_vram_max_quality**, the harness generates images from a fixed prompt set, computes CLIP score against the prompts, and measures peak memory consumption (using resource.getrusage on Linux or equivalent APIs on other platforms). The result is a set of (memory, quality) pairs. Configurations that are Pareto-dominated—that is, there exists another configuration with both lower memory and higher quality—are eliminated from the ranking.

For **max_editing_consistency**, the harness performs a sequence of edits on a reference image, computes LPIPS between the original and edited images in masked regions, and averages across the edit sequence. The LPIPS model and its version are recorded. Lower LPIPS indicates better consistency.

For **fastest_inference**, the harness measures wall-clock latency for a fixed number of warm-up and measured iterations. The median latency is reported, along with the 95th percentile to capture variance. Configurations with high variance (coefficient of variation > 0.2) are flagged for further investigation.

The output of Phase 2 is a ranked table for each objective. The table includes the configuration tuple, the measured metric value, the provenance manifest identifier, and a confidence score that reflects the number of benchmark samples and the variance of the measurements.

### 4.3 Phase 3 — Gap Flagging

The harness's most valuable output is not the ranked configurations. It is the set of gaps: combinations in the search space for which no verified benchmark exists, or for which the benchmark reveals a failure that was not anticipated.

Gaps are flagged in three categories:

- **Unverified configurations:** Model-task-quantization combinations that are physically realizable (the model exists, the quantization format is available, the runtime supports it) but for which no public benchmark has been published. These are marked "unverified — requires local Aetherion benchmark" and prioritized for local testing if the objective is important to the build.
- **Licensing conflicts:** Configurations that would satisfy an objective but whose license is incompatible with the intended use. FLUX Kontext for commercial applications is the canonical example. The harness surfaces these conflicts explicitly rather than burying them in a license file.
- **Quality cliffs:** Configurations that pass a minimum quality threshold at one quantization level but fail catastrophically at the next lower level. For example, Ming-Image's text rendering may achieve acceptable OCR accuracy at Q5_K_M but collapse to illegible output at Q3_K_M. The harness identifies these cliffs and records the bit-width at which the cliff occurs, so that the build can avoid the unsafe region.

### 4.4 Iterative Refinement

The harness is not a one-shot process. After each run, the results inform the next run's search space. Configurations that consistently fail objectives are pruned. Configurations that show promise but have high variance are re-tested with more samples. New model releases and quantization formats enter the catalog and trigger a re-run of the relevant objectives.

The iterative refinement discipline is what separates the harness from a static benchmark suite. A benchmark suite answers a fixed question: "How do these models compare on these metrics?" The harness answers a moving question: "Given the current state of the open-weight ecosystem and the current constraints of the target hardware, which configuration best satisfies the objective, and what has changed since the last run?"

The recommended cadence is quarterly. The open-weight DiT ecosystem is evolving rapidly—new models, new quantization formats, new runtime optimizations. A harness run from Q1 may be obsolete by Q3. The quarterly re-run is not bureaucracy; it is the mechanism by which the build remains current.
