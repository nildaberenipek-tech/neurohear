#!/bin/sh
# Download the LibriSpeech parts we use (about 1.3 GB) into data/.
set -e
base=https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/all
mkdir -p data
for part in test.clean/0000 train.clean.100/0000 train.clean.100/0007; do
  curl -fL -o "data/$(echo $part | tr / _).parquet" "$base/$part.parquet"
done
