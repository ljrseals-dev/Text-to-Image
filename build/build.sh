#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
if command -v rsvg-convert >/dev/null; then
  rsvg-convert -w 1600 cover/cover.svg -o cover/cover.png
elif command -v inkscape >/dev/null; then
  inkscape cover/cover.svg -w 1600 -o cover/cover.png
else
  echo "No SVG rasterizer found; EPUB will build without a cover image." >&2
fi
FILES=$(ls manuscript/*.md | sort)
pandoc metadata.yaml $FILES --toc --toc-depth=2 -o dist/text-to-image-home-cpu.epub
pandoc metadata.yaml $FILES --toc --standalone -o dist/text-to-image-home-cpu.html
command -v xelatex >/dev/null && pandoc metadata.yaml $FILES --toc --pdf-engine=xelatex -o dist/text-to-image-home-cpu.pdf || true
echo "Built into dist/"
