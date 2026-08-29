#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d "$SCRIPT_DIR/.venv" ]; then
    echo "❌ Virtual environment .venv belum ditemukan. Jalankan ./setup_env.sh terlebih dahulu."
    exit 1
fi

source "$SCRIPT_DIR/.venv/bin/activate"

# Optimasi download Hugging Face (jika hf_transfer terpasang)
export HF_HUB_ENABLE_HF_TRANSFER=1

# Pengaturan FastH3 & Gradio
export H3_MODEL_REPO="${H3_MODEL_REPO:-FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree}"
export H3_ATTENTION="${H3_ATTENTION:-vsa}"
export H3_PLACEMENT="${H3_PLACEMENT:-lazy}"
export GRADIO_SERVER_NAME="${GRADIO_SERVER_NAME:-0.0.0.0}"
export GRADIO_SERVER_PORT="${GRADIO_SERVER_PORT:-7860}"

echo "============================================================"
echo "🎬 Menjalankan FastH3 Local Web Server"
echo "Model Repo     : $H3_MODEL_REPO"
echo "Attention Mode : $H3_ATTENTION"
echo "Placement      : $H3_PLACEMENT"
echo "Server URL     : http://$GRADIO_SERVER_NAME:$GRADIO_SERVER_PORT"
echo "============================================================"

python app.py "$@"
