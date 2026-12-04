#!/usr/bin/env bash
sudo apt update
sudo apt install \
  ca-certificates \
  curl \
  make \
  python3 \
  python3-venv \
  tzdata \
  zstd

if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi

export OLLAMA_HOST=127.0.0.1:11434
if ! ollama list >/dev/null 2>&1; then
  sudo systemctl start ollama
  curl -fsS --retry 5 --retry-connrefused \
    -o /dev/null "http://$OLLAMA_HOST/api/tags"
fi

ollama pull lfm3:1.7b
ollama pull hf.co/LiquidAI/LFM2.5-Embedding-350M-GGUF:Q8_0
