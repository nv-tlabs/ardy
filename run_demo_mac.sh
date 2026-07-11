#!/usr/bin/env bash
# Launch the ARDY interactive demo on macOS (Apple Silicon, no CUDA).
#
# Usage:
#   ./run_demo_mac.sh                 # model on MPS (GPU), text encoder on CPU
#   ARDY_DEVICE=cpu ./run_demo_mac.sh # force CPU
#
# Then open http://localhost:2333 in a browser — the default model loads
# automatically. Press Space to play/pause.
set -e
cd "$(dirname "$0")"

PY=.venv/bin/python
[[ -x "$PY" ]] || PY=python3

# One-time setup: local copies of the LLM2Vec adapter repos, with the base
# model repointed from the gated meta-llama repo to the ungated (byte-identical)
# NousResearch mirror. Requires huggingface_hub (installed with the demo).
if [[ ! -d "$PWD/text_encoders/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp" ]]; then
  echo "Setting up text-encoder adapters (one-time ~330MB download)..."
  "$PY" - <<'EOF'
import json
from huggingface_hub import snapshot_download

MIRROR = "NousResearch/Meta-Llama-3-8B-Instruct"
repo = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
snapshot_download(repo_id=repo, local_dir=f"text_encoders/{repo}")
snapshot_download(
    repo_id="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
    local_dir="text_encoders/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
)
cfg_path = f"text_encoders/{repo}/adapter_config.json"
with open(cfg_path) as f:
    cfg = json.load(f)
cfg["base_model_name_or_path"] = MIRROR
with open(cfg_path, "w") as f:
    json.dump(cfg, f, indent=2)
print("text-encoder adapters ready under text_encoders/")
EOF
fi

# Local LLM2Vec adapter repos (see above).
export TEXT_ENCODERS_DIR="$PWD/text_encoders"

# Pick MPS automatically on Apple Silicon; override with ARDY_DEVICE=cpu.
if [[ -z "${ARDY_DEVICE}" ]]; then
  export ARDY_DEVICE=mps
fi

exec "$PY" -u scripts/run_demo.py --no-compile "$@"
