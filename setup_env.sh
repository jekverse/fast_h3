#!/usr/bin/env bash
set -e

# ==============================================================================
# FastH3 Setup Script for NVIDIA RTX PRO 6000 Blackwell (sm120)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "🚀 Memulai Instalasi Lingkungan FastH3 di: $SCRIPT_DIR"
echo "============================================================"

# 1. Pastikan uv atau python venv tersedia
if ! command -v uv &> /dev/null; then
    echo "📦 uv tidak ditemukan, menginstall uv..."
    pip install uv || pip3 install uv
fi

# 2. Buat Virtual Environment jika belum ada
if [ ! -d "$SCRIPT_DIR/.venv" ]; then
    echo "📦 Membuat virtual environment Python di .venv..."
    uv venv "$SCRIPT_DIR/.venv" --python 3.12
else
    echo "✅ Virtual environment .venv sudah ada."
fi

# 3. Install PyTorch + Triton dengan dukungan CUDA untuk Blackwell (cu128)
echo "📦 Menginstall PyTorch & Triton (CUDA 12.8)..."
uv pip install --python "$SCRIPT_DIR/.venv/bin/python" torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 4. Install dependensi lainnya dari requirements.txt
echo "📦 Menginstall dependensi FastH3 & Gradio..."
uv pip install --python "$SCRIPT_DIR/.venv/bin/python" -r "$SCRIPT_DIR/requirements.txt"

# 5. (Opsional) Pre-download seluruh bobot model FastH3 + Qwen3-VL
if [[ "$*" == *"--download-models"* ]] || [[ "$*" == *"-d"* ]]; then
    echo "============================================================"
    echo "📥 Mengunduh seluruh bobot model FastH3 & Text Encoder..."
    echo "============================================================"
    "$SCRIPT_DIR/.venv/bin/python" -c '
from huggingface_hub import snapshot_download
print("Mengunduh model FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree...")
snapshot_download("FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree")
print("✅ Seluruh bobot model berhasil diunduh dan tersimpan di cache!")
'
fi

# 6. Verifikasi GPU & PyTorch
echo "============================================================"
echo "🔍 Melakukan Verifikasi Environment & GPU..."
"$SCRIPT_DIR/.venv/bin/python" -c '
import torch
print("------------------------------------------------------------")
print(f"PyTorch Version  : {torch.__version__}")
print(f"CUDA Available   : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device Name  : {torch.cuda.get_device_name(0)}")
    print(f"Compute Capab.   : {torch.cuda.get_device_capability(0)}")
    print(f"Total VRAM       : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
print("------------------------------------------------------------")
import diffusers, transformers, accelerate, gradio, av, safetensors, triton
print(f"Diffusers        : {diffusers.__version__}")
print(f"Transformers     : {transformers.__version__}")
print(f"Triton           : {triton.__version__}")
print(f"Gradio           : {gradio.__version__}")
print("------------------------------------------------------------")
print("✅ Semua dependensi utama berhasil diverifikasi!")
'

echo "============================================================"
echo "🎉 Instalasi Lingkungan Berhasil Selesai!"
echo "Untuk menjalankan FastH3, jalankan: ./run.sh"
echo "============================================================"
