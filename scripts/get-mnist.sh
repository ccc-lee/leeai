#!/bin/sh
# Download MNIST (IDX files, ~11 MB gzipped) into data/mnist.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/mnist
cd data/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  [ -f "$f" ] && continue
  curl -sfL -o "$f.gz" "https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz"
  gunzip -f "$f.gz"
done
ls -l
