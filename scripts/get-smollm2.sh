#!/bin/sh
# Download SmolLM2-135M (Hugging Face: HuggingFaceTB/SmolLM2-135M; safetensors BF16 ~270 MB, tokenizer, config)
# into data/smollm2-135m.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/smollm2-135m
cd data/smollm2-135m
base=https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main
for f in config.json tokenizer.json model.safetensors; do
  [ -f "$f" ] && continue
  curl -sfL -o "$f.part" "$base/$f" && mv "$f.part" "$f"
done
ls -l
