# Appendices

## Appendix A: Harness Configuration Templates

### A.1 Objective Definitions

Each objective is defined as a YAML document with a metric, a direction, and a threshold:

```yaml
objective: max_text_rendering_fidelity
metric: character_error_rate
direction: minimize
threshold: 0.12
ocr_engine: tesseract
ocr_version: "5.3.3"
benchmark_set: text_rendering_v2
seeds: [42, 43, 44, 45, 46]
resolutions: [512, 768]
```

### A.2 Search-Space YAML Schema

```yaml
search_space:
  model_family:
    - ming-image-0.2-design
    - qwen-image-edit
    - flux-kontext
    - z-image-turbo
    - sdxl
  task_adapter:
    - text-to-image
    - instruction-editing
    - inpainting
    - controlnet-pose
    - controlnet-depth
  quantization:
    dit: [Q2_K, Q3_K_M, Q4_0, Q4_K_M, Q5_K_M, Q6_K, Q8_0]
    text_encoder: [Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0]
    vae: [Q8_0, BF16]
  runtime:
    - sd-cpp
    - llama-cpp
    - torch-compile
    - ipex
    - openvino
  hardware_tier:
    - tier1: {ram: 8, cores: 6, bandwidth: 40}
    - tier2: {ram: 16, cores: 8, bandwidth: 60}
    - tier3: {ram: 32, cores: 16, bandwidth: 80}
    - tier4: {ram: 64, cores: 24, bandwidth: 100}
```

### A.3 Cost-Ceiling Configuration

```yaml
cost_ceiling:
  wall_clock_hours: 24
  energy_kwh: 2.5
  human_hours: 4
  action_on_exceed: prune_and_require_authorization
```

### A.4 Provenance Manifest Schema

```json
{
  "$schema": "https://aetherion.studio/schemas/provenance-v1.json",
  "run_id": "uuid",
  "timestamp": "ISO-8601",
  "configurations": [
    {
      "tuple": ["ming-image-0.2-design", "text-to-image", "Q4_K_M", "sd-cpp", "tier3"],
      "artifacts": [
        {"path": "dit.gguf", "sha256": "...", "license": "MIT", "provenance": "verified"},
        {"path": "text_encoder.gguf", "sha256": "...", "license": "MIT", "provenance": "documented"}
      ],
      "runtime": {"sd_cpp_commit": "...", "python": "...", "torch": "..."},
      "hardware": {"cpu": "...", "cores": 16, "ram_mb": 32768, "bandwidth_gbs": 82},
      "results": {"cer_median": 0.072, "cer_p95": 0.134, "peak_rss_mb": 15900}
    }
  ]
}
```

---

## Appendix B: Verified Model & Quantization Catalog

| Model | Params | License | GGUF Availability | Recommended Tier | Notes |
|---|---|---|---|---|---|
| Ming-Image 0.2 Design | 6B DiT + 17B MoE TE | MIT | Q2_K–Q6_K (DiT), Q3_K_M–Q4_K_M (TE) | Tier 3 (32 GB+) | Text encoder dominates memory |
| Qwen-Image-Edit | 20B | Apache 2.0 | Distilled GGUF with 4/8-step Lightning LoRA | Tier 3 (32 GB+) | Best text editing at high quant |
| FLUX.1 Kontext | 12B | Non-commercial | Q4_K_M–Q8_0 | Tier 2 (16 GB) | Strongest consistency; license-gated |
| Z-Image-Turbo | 6B | Apache 2.0 | Q4_K_M–Q8_0 | Tier 2 (16 GB) | Fastest CPU inference; weak typography |
| SDXL | 2.6B UNet | CreativeML OpenRAIL | Q4_K_M–Q8_0 | Tier 2 (16 GB) | Inpainting and low-memory fallback |
| SDXL Inpainting | 2.6B UNet | CreativeML OpenRAIL | Q4_K_M | Tier 2 (16 GB) | Mask-driven repair |
| Real-ESRGAN | ~17M | BSD-3-Clause | ncnn executable, OpenVINO INT4 | Tier 1 (8 GB+) | CPU-viable upscaling |
| Ming-Image Layer | 6B | MIT | Community GGUF (Q4_K_M) | Tier 3 (32 GB+) | Layer decomposition; quality degrades at low quant |

---

## Appendix C: CPU Inference Cookbook

### C.1 torch.compile for DiT Inference on CPU

```python
import torch
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(
    "path/to/model",
    torch_dtype=torch.bfloat16,
)
pipe.unet = torch.compile(pipe.unet, mode="max-autotune", dynamic=False)
pipe.transformer = torch.compile(pipe.transformer, mode="max-autotune", dynamic=False)

image = pipe(
    prompt="a cat",
    num_inference_steps=4,
    guidance_scale=0.0,
    height=512,
    width=512,
).images[0]
```

The `dynamic=False` flag specializes the compiled kernels for the fixed input shapes. If variable resolutions are required, use `dynamic=True` and accept a lower optimization ceiling.

### C.2 GGUF Quantization from a Native Checkpoint

```bash
# Convert the native safetensors checkpoint to GGUF FP16
python convert_to_gguf.py --model path/to/native --outtype f16 --outfile model-f16.gguf

# Quantize to Q4_K_M
./quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M

# Verify the SHA-256 of the source and the output
sha256sum model-f16.gguf model-Q4_K_M.gguf
```

The harness requires the SHA-256 of both the source and the quantized output in the provenance manifest.

### C.3 stable-diffusion.cpp CPU Inference

```bash
./sd \
  -m model-Q4_K_M.gguf \
  --clip-on-cpu \
  --vae-on-cpu \
  -p "a cat" \
  --steps 4 \
  --width 512 \
  --height 512 \
  --seed 42
```

The `--clip-on-cpu` and `--vae-on-cpu` flags force the text encoder and VAE to run on the CPU, which is the only mode on a CPU-only system. On a hybrid system, these flags prevent accidental GPU offload that would violate the provenance manifest's hardware descriptor.

### C.4 OpenVINO INT4 Real-ESRGAN Upscaling

```python
from openvino.runtime import Core
import cv2

core = Core()
model = core.read_model("realesrgan_x4plus_int4_w4a16.xml")
compiled = core.compile_model(model, "CPU")

# Tiled upscaling for memory-constrained systems
tile_size = 128
# (tiling logic omitted for brevity; see the OpenVINO Real-ESRGAN repository)
```

The INT4 W4A16 model is 11.0 MB and runs on any CPU with AVX2 support. Tiling is required for inputs larger than 512×512 to avoid memory exhaustion.
