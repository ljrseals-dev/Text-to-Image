# Part VII: The Road Ahead

## Chapter 13: From Home CPU to Hybrid Workflows

### 13.1 CPU-First, GPU-Assisted

The home-CPU build is not a rejection of GPUs. It is a CPU-first architecture that uses the CPU for daily iteration and reserves GPU resources for tasks that exceed the CPU's capability. The hybrid workflow is the practical deployment model for builders who have access to a GPU, whether local or rented.

The division of labor is:

- **Composition and text generation:** CPU, using Ming-Image Q4_K_M (Tier 3) or FLUX Kontext Q4_K_M (Tier 2). The CPU is fast enough for batch generation at 512×512–768×768, and the offline operation is a feature, not a limitation.
- **Final upscaling:** GPU-assisted, using Real-ESRGAN on a rented GPU instance or a local GPU. A 2048×2048 upscale from 512×512 takes 30–60 seconds on a CPU with tiled processing and 3–5 seconds on a mid-range GPU. The GPU is not required for the generative work; it is an accelerator for the post-processing.
- **Reference benchmarking:** Cloud GPU (A100 or equivalent), using the same benchmark suite and provenance manifest. The cloud GPU provides the reference latency and quality numbers against which the CPU build is compared. The comparison is not "CPU vs. GPU"; it is "CPU build vs. reference GPU build," and the harness quantifies the gap.

The hybrid workflow does not violate the book's CPU-first premise. It acknowledges that some tasks—upscaling, large-batch benchmarking, and high-resolution generation—are better suited to a GPU, and it provides a documented path for offloading those tasks without abandoning the offline, provenance-first architecture of the CPU build.

### 13.2 Cloud Bursting for Benchmarking

Cloud bursting is the practice of running benchmark jobs on rented cloud instances when the local hardware cannot complete them within a reasonable time. For the harness, cloud bursting serves two purposes: reference generation (running the benchmark suite on a GPU to establish the reference metrics) and scale testing (running configurations that exceed the local memory budget to determine whether they would be viable on a larger system).

The harness's cloud-bursting workflow is:

1. **Package the benchmark:** Export the benchmark prompts, seeds, and metric implementations as a portable bundle.
2. **Provision the instance:** Launch a cloud GPU instance with the required runtime (PyTorch, diffusers, llama.cpp) and the model weights.
3. **Run the benchmark:** Execute the harness on the cloud instance, with the same provenance manifest format as the local runs.
4. **Compare and record:** Import the cloud results into the local harness database and compare them against the CPU results.

The cloud instance is not a permanent part of the build. It is a reference instrument, used to establish the benchmark against which the CPU build is measured. The harness records the cloud instance type, the provider, and the cost per benchmark run in the provenance manifest, so that the comparison is fully auditable.

### 13.3 The Open-Weight Nano Banana Race

The open-weight ecosystem is converging on the capabilities that Nano Banana pioneered. Qwen-Image-Edit, FLUX Kontext, Ming-Image, and Z-Image-Turbo are all moving toward instruction-based editing, structural preservation, and text rendering. The home-CPU build is a moving target: the harness must be re-run quarterly as new models and quantization formats emerge.

The harness's re-run cadence is:

- **Monthly:** Check for new model releases and quantization formats. Update the catalog with unverified entries.
- **Quarterly:** Run the full benchmark suite on the updated catalog. Re-rank the configurations per objective. Publish the updated capability map.
- **Annually:** Review the hardware tiers and the objective definitions. Update the benchmark set if the capability frontier has shifted enough that the old benchmarks no longer discriminate between configurations.

The re-run is not bureaucracy. It is the mechanism by which the build remains current. A configuration that was Pareto-optimal in Q1 may be dominated by a new release in Q3. The harness's value is that it detects this shift mechanically, rather than relying on the builder's attention to the ecosystem.

---

## Chapter 14: Conclusion — What "Nano Banana on a Home CPU" Really Means

Nano Banana on a home CPU does not mean replicating Gemini 3.6 Flash's multimodal backbone on a consumer processor. That is not achievable, and the book has documented why: the thirteen-image context window, the unified multimodal token space, and the hundred-billion-parameter scale are architecture-dependent and scale-dependent capabilities that no amount of engineering on a 16-core CPU can replicate.

What it does mean is building a capability-targeted DiT pipeline—text-to-image generation, instruction editing, layer decomposition, and ControlNet-guided composition—that runs entirely offline, with quantified trade-offs and documented provenance. The book has shown how to build this pipeline, how to benchmark it against Nano Banana, and how to document its failure modes.

The Boy Scouts Harness is the instrument that keeps the build honest. Every feature is searched, every configuration is scored, and every claim is benchmarked. The harness does not promise parity with Nano Banana. It promises measurement: a reproducible, auditable record of what the home-CPU build can do, how well it does it, and where it fails.

The "Be Prepared" rule is the book's final lesson. A feature without a benchmark is a guess. A benchmark without provenance is an anecdote. A build without documented failure modes is a demo, not an engineering artifact. The home-CPU builder who follows the harness methodology will have a system that is slower and less capable than Nano Banana, but it will be a system they understand, trust, and can reproduce. That is the trade, and it is a trade worth making.
