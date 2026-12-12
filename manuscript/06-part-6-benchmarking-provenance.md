# Part VI: Benchmarking and Provenance — The Aetherion Ethos

## Chapter 11: Controlled Benchmarking Against Nano Banana

### 11.1 The No-Victory-Without-Benchmark Principle

Aetherion Studio's core stance is that no claim of parity or superiority is valid without a reproducible, controlled comparison. This principle applies with full force to the home-CPU build. It is not enough to say "this looks good" or "this is almost as good as Nano Banana." The harness must measure what is almost as good, how it was measured, and what variables were controlled.

The benchmarking methodology has three requirements:

1. **Fixed inputs:** The same prompts, seeds, resolutions, and step counts must be used for every configuration being compared. If a configuration cannot run at the specified resolution or step count, that is recorded as a failure, not excused as a limitation.
2. **Recorded provenance:** Every benchmark run must include a complete provenance manifest (model hashes, licenses, quantization sources, runtime versions, hardware descriptors). A benchmark without provenance is an anecdote.
3. **Published negative results:** A benchmark that shows where the home-CPU build fails is more valuable than one that hides failures. The harness publishes failure rates alongside success metrics, and the book reports both.

The principle is not an abstraction. It has concrete consequences for how the harness is operated. When the harness benchmarks FLUX Kontext against Nano Banana, it does not compare FLUX Kontext's best output against Nano Banana's average output. It compares the median and 95th percentile metrics across a fixed benchmark set, with identical prompts and seeds, and reports the full distribution. If FLUX Kontext fails on 30% of the benchmark prompts, that failure rate is reported alongside its median score.

### 11.2 Designing the Benchmark Suite

The benchmark suite is designed around four primary metrics, each targeting a different capability:

- **Text rendering (OCR accuracy):** The benchmark generates images with known text content, runs OCR, and computes character error rate. The benchmark set includes 120 prompts across display text, body text, and mixed compositions. The OCR engine is Tesseract 5.3.3, and the CER thresholds are 0.10 for display text and 0.15 for body text.
- **Composition fidelity (CLIP score):** The benchmark generates images from captions and computes CLIP score (ViT-L/14) between the generated image and the caption. The benchmark set includes 200 captions spanning objects, scenes, styles, and relationships. The CLIP score threshold for "acceptable composition" is 0.28.
- **Editing consistency (LPIPS):** The benchmark performs a fixed three-step edit sequence on 30 reference images and computes LPIPS in the unmasked region after each step. The LPIPS threshold for "acceptable consistency" is 0.15.
- **Layer decomposition quality (mask IoU):** The benchmark decomposes 50 design images into layers and computes mask IoU against human-annotated reference decompositions. The threshold for "acceptable decomposition" is 0.70 IoU per layer, with a minimum of two layers above threshold.

The benchmark suite is versioned. When the harness is re-run with new models or quantization formats, the benchmark set and the metric implementations are held constant, so that the comparison is valid across runs. The harness records the benchmark suite version in every provenance manifest.

### 11.3 Reference Configurations

The reference configuration for Nano Banana is Nano Banana 3 via the Gemini API, accessed through Google's official API endpoint. The harness records the model version, the API endpoint, the request timestamp, and the response metadata (including any usage or latency information that Google exposes). The reference configuration is not reproducible in the sense that the model weights are not available, but the API calls are logged and the responses are stored, so that the comparison can be audited.

The reference configuration for the home-CPU build is Ming-Image 0.2 Design Q4_K_M (Tier 3), FLUX Kontext Q4_K_M (Tier 2), and Qwen-Image-Edit distilled Q4_K_M (Tier 3). The harness benchmarks each configuration against the same benchmark suite and records the full metrics distribution.

The comparison is not a claim that the home-CPU build matches Nano Banana. The expected result is that the home-CPU build falls short on every metric, and the benchmark's purpose is to quantify how far short. A benchmark that shows a 0.07 CER gap on display text and a 0.05 LPIPS gap on editing consistency is more useful than a benchmark that claims "close enough" without numbers.

### 11.4 Publishing Negative Results

The harness's most valuable output is the set of negative results: configurations that failed, metrics that fell below threshold, and failure modes that were not anticipated. The book documents these explicitly:

- Z-Image-Turbo fails display-text rendering at Q4_K_M, with a median CER of 0.147 (above the 0.12 threshold). The failure mode is character deformation in short strings: the model produces glyphs that are almost, but not quite, correct, which OCR rejects.
- Qwen-Image-Edit at Q3_K_M fails text editing (font/style preservation) with a CER of 0.18 on the editing benchmark. The failure mode is font collapse: the model changes the text content but also changes the font and size, violating the editing instruction.
- Ming-Image Q4_K_M with Q3_K_M text encoder fails complex layouts, with a CER of 0.21 for prompts requiring text in multiple regions. The failure mode is spatial drift: the model renders the correct text but places it in the wrong location.

These negative results are not failures of the book. They are the book's contribution. A builder who knows that Z-Image-Turbo will fail on display text, and why, can make an informed decision about whether to use it for a speed-critical application that does not require text. A builder who does not know this will discover it through expensive trial and error.

---

## Chapter 12: Provenance, Licensing, and Reproducibility

### 12.1 The Weight Provenance Ledger

Every model weight used in the build is recorded in a provenance ledger: a structured file that records the SHA-256 hash, the model card URL, the license identifier, the quantization source, and the download timestamp. The ledger is not optional documentation; it is a required artifact of every build.

The ledger format is JSON, with one entry per weight file:

```json
{
  "artifact_id": "ming-image-0.2-design-dit-q4_k_m",
  "sha256": "a3f4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f3a4",
  "model_card_url": "https://huggingface.co/inclusionAI/Ming-Image-0.2-Design",
  "license": "MIT",
  "quantization": {
    "type": "Q4_K_M",
    "source": "native_checkpoint",
    "tool": "llama.cpp",
    "tool_version": "b4521"
  },
  "download_timestamp": "2026-12-01T14:32:00Z"
}
```

The ledger is validated against the harness's rules: every artifact must have a SHA-256 hash, a license identifier, and a quantization source. Artifacts with a missing or ambiguous license are flagged as "provenance risk" and excluded from the verified catalog until the license is clarified.

### 12.2 License-Gated Downloads

Some model weights are released under licenses that restrict commercial use or require explicit acknowledgment. FLUX.1 Kontext dev is the canonical example: the FLUX [dev] Non-Commercial License prohibits commercial use of the weights, though generated images may be used commercially except to train a competing model.

The harness treats license compliance as a blocking constraint, not a warning. When a configuration includes a license-gated model, the harness requires an explicit acknowledgment flag before the configuration is included in the verified catalog. The acknowledgment is recorded in the provenance manifest with a timestamp and a user identifier.

The license gate is not a legal opinion. It is a mechanical check that ensures the builder has seen the license terms and has made a conscious decision to accept them. The harness does not attempt to interpret licenses or provide legal advice. It records the license identifier and enforces the acknowledgment requirement.

### 12.3 Reproducible Environment Specifications

A benchmark without an environment specification is not reproducible. The harness records the following environment properties for every benchmark run:

- **Python version:** The exact version (e.g., 3.11.9), not just "Python 3.11."
- **PyTorch version:** The exact version (e.g., 2.5.1), including the CUDA or CPU-only build variant.
- **torch.compile backend:** The backend and mode (e.g., inductor, max-autotune), plus the PyTorch commit hash if a nightly build is used.
- **llama.cpp commit hash:** The exact git commit, not just "latest."
- **stable-diffusion.cpp commit hash:** The exact git commit.
- **IPEX version (if used):** The exact version.
- **OpenVINO version (if used):** The exact version.
- **Operating system:** The distribution and version (e.g., Ubuntu 24.04 LTS).
- **CPU model and microarchitecture:** The exact model (e.g., AMD Ryzen 9 7950X), the core count, the AVX-512/AMX support, and the L3 cache size.
- **RAM type, speed, and measured bandwidth:** The type (DDR5), the speed (5600 MT/s), and the measured bandwidth (e.g., 82 GB/s, measured with STREAM).
- **Storage type:** NVMe SSD (model loading is I/O-bound, and the storage type affects warm-up time).

The hardware descriptor is not optional. A benchmark that reports "16-core CPU" without specifying the microarchitecture and memory bandwidth is not reproducible, because CPU generation and memory bandwidth are the dominant determinants of inference latency.

### 12.4 The GGUF Provenance Problem

GGUF quantization is the dominant distribution format for open-weight diffusion models, and it introduces a provenance problem that the harness must address explicitly. When a model is downloaded as an already-quantized GGUF, the lineage back to the native checkpoint is often lost. The quantizer may have used a different base precision (FP16 vs. BF16), a different quantization tool version, or a different calibration dataset for methods that require calibration.

The harness treats downloaded GGUFs as "unverified provenance" unless the quantizer publishes the exact source checkpoint hash and the quantization command. When those details are available, the harness verifies the provenance and records it in the ledger. When they are not, the harness records the GGUF source URL and the download date, and tags the benchmark result with a provenance confidence level:

- **Verified:** The GGUF was quantized by the harness from the native checkpoint using a pinned tool version. Highest confidence.
- **Documented:** The GGUF was downloaded from a third-party quantizer that publishes the source checkpoint hash and the quantization command. Medium confidence.
- **Unverified:** The GGUF was downloaded without provenance documentation. Low confidence; benchmark results are tagged as "anecdotal."

The harness recommends requantizing from the native checkpoint wherever feasible, even when a third-party GGUF is available. The requantization takes 15–60 minutes on a CPU, but it produces a provenance-verified artifact that can be audited and reproduced. The `--allow-requantize` trap is the reason for this recommendation: requantizing an already-quantized GGUF compounds quantization error, and the harness refuses to certify a configuration that uses a requantized GGUF without explicit acknowledgment of the quality risk.
