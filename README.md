<p align="center"><img src="cover/cover.svg" alt="Cover: Text-to-Image on the Home CPU" width="360"></p>

# Text-to-Image on the Home CPU

**Building a Nano Banana-Class Model with the Boy Scouts Harness**
*A systematic engineering guide to diffusion-transformer image generation and editing on consumer hardware*

**Authors:** Lewis James Seals Jr and Laila Star Seals
**Publisher:** Lewis Seals Publishing L3C

## Contents

| Part | Title | File |
|------|-------|------|
| I | The Target Architecture — What Makes Nano Banana Different (Ch. 1–2) | `manuscript/01-part-1-target-architecture.md` |
| II | The Boy Scouts Harness — A Methodology for Systematic Feature Discovery (Ch. 3–4) | `manuscript/02-part-2-boy-scouts-harness.md` |
| III | CPU Inference Engineering (Ch. 5–6) | `manuscript/03-part-3-cpu-inference.md` |
| IV | Building the Model (Ch. 7–8) | `manuscript/04-part-4-building-the-model.md` |
| V | Feature Search (Ch. 9–10) | `manuscript/05-part-5-feature-search.md` |
| VI | Benchmarking and Provenance — The Aetherion Ethos (Ch. 11–12) | `manuscript/06-part-6-benchmarking-provenance.md` |
| VII | The Road Ahead (Ch. 13–14) | `manuscript/07-part-7-road-ahead.md` |
| — | Appendices A–C (templates, model catalog, CPU cookbook) | `manuscript/08-appendices.md` |

The manuscript is complete (14 chapters, 3 appendices). The build picks files up in filename order.

## Layout

```
cover/cover.svg      Front cover (1600x2560 SVG, source of truth)
manuscript/          One Markdown file per part
build/build.sh       Builds EPUB/PDF/HTML with pandoc (optional)
metadata.yaml        Title, authors, publisher
```

## Build

```bash
./build/build.sh        # needs pandoc (+ a LaTeX engine for PDF); cover PNG needs rsvg-convert or inkscape
```

## Rights

© Lewis James Seals Jr and Laila Star Seals. Published by Lewis Seals Publishing L3C. All rights reserved.
