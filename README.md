<p align="center"><img src="cover/cover.svg" alt="Cover: Text-to-Image on the Home CPU" width="360"></p>

# Text-to-Image on the Home CPU

**Building a Nano Banana-Class Model with the Boy Scouts Harness**
*A systematic engineering guide to diffusion-transformer image generation and editing on consumer hardware*

**Authors:** Lewis James Seals Jr and Laila Star Seals
**Publisher:** Lewis Seals Publishing L3C

## Contents

| Part | Title | Status |
|------|-------|--------|
| I | The Target Architecture — What Makes Nano Banana Different (Ch. 1–2) | Drafted: `manuscript/01-part-1-target-architecture.md` |
| II | The Boy Scouts Harness — A Methodology for Systematic Feature Discovery (Ch. 3–4) | Drafted: `manuscript/02-part-2-boy-scouts-harness.md` |
| III | CPU Inference Engineering (Ch. 5–6) | Drafted: `manuscript/03-part-3-cpu-inference.md` |
| IV | Building the Model | Outlined, not yet in repo |
| V | Feature Search | Outlined, not yet in repo |
| VI | Benchmarking and Provenance | Outlined, not yet in repo |
| VII | The Road Ahead | Outlined, not yet in repo |
| — | Appendices A–C | Outlined, not yet in repo |

Add new parts as `manuscript/NN-part-N-title.md`; the build picks them up in filename order.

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
