#!/bin/sh
# Download CIFAR-10 (binary version, ~163 MB) into data/cifar10: data_batch_1..5.bin, test_batch.bin.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/cifar10
cd data/cifar10
[ -f test_batch.bin ] && { ls -l; exit 0; }
curl -sfL -o cifar-10-binary.tar.gz "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
tar -xzf cifar-10-binary.tar.gz --strip-components=1
rm cifar-10-binary.tar.gz
ls -l
