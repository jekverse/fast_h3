# 🎬 FastH3 100% Full Lokal (MiniMax-H3 4-Step VSA)

Panduan eksekusi **100% Full Lokal & Offline** untuk **FastH3 (MiniMax-H3 4-step VSA Preview)** pada GPU NVIDIA **RTX PRO 6000 Blackwell (sm120, 96 GB VRAM)**.

---

## 📊 Benchmark Kecepatan Generasi (RTX PRO 6000 Blackwell)

| Resolusi | Durasi Video | Text Encoding (CPU) | Denoise + Decode (GPU) | Kecepatan Step | ⏱️ Total Waktu Generasi | Peak VRAM |
|---|---|---|---|---|---|---|
| **`960x544 · 16:9 fast`** | 5.17s (124 frames) | 2.63 detik | 21.91 detik | **5.48s / step** | **`25.53 detik`** | 81.99 GB |
| **`1344x768 · 16:9 full`** | 5.17s (124 frames) | 1.43 detik | 38.80 detik | **9.71s / step** | **`40.23 detik`** | 83.91 GB |

---

## 🌟 Keunggulan Mode 100% Full Lokal

- 🟢 **Bebas Token:** Sama sekali tidak membutuhkan token Hugging Face.
- 🟢 **100% Offline:** Text Encoding (Qwen3-VL ~62 GB) dan Video+Audio Denoising (FastH3 4-step ~75.7 GB) berjalan mandiri di server lokal Anda.
- 🟢 **Encoding Instan:** Prompt encoding selesai dalam $\approx 1\text{--}2\text{ detik}$ langsung di CPU/RAM lokal tanpa antrian publik.
- 🟢 **Unquantized bfloat16:** Berjalan pada presisi penuh tanpa penurunan kualitas (*full precision*).
- 🟢 **Slider Durasi hingga 20 Detik:** Mendukung pembuatan video dari 2 detik hingga 20 detik.

---

## 🛠️ Panduan Instalasi dari Nol (Fresh Setup)

Kapan pun Anda berpindah server atau menginstal ulang di mesin baru, ikuti **3 langkah mudah** ini:

### 1. Clone Repository
```bash
git clone https://github.com/jekverse/fast_h3.git
cd fast_h3
```

### 2. Jalankan Instalasi Otomatis (1-Klik)
Skrip ini akan otomatis membuat `.venv`, menginstal PyTorch CUDA 12.8 (Blackwell), Triton kernel, Diffusers, dan semua dependensi:
```bash
chmod +x setup_env.sh run.sh
./setup_env.sh
```

*(Opsional: Jika ingin langsung mengunduh seluruh bobot model ~142 GB saat setup, tambahkan flag `--download-models`)*:
```bash
./setup_env.sh --download-models
```

### 3. Jalankan Server Web UI
```bash
./run.sh
```

Akses Web UI di browser Anda:
👉 **`http://localhost:7860`** (atau `http://<IP_SERVER>:7860`)

---

## 📁 Struktur Direktori Repository

```text
fast_h3/
├── .venv/                         # Virtual environment Python terisolasi (dibuat otomatis)
├── setup_env.sh                   # Script instalasi otomatis 1-klik
├── run.sh                         # Script eksekusi web server 1-klik
├── app.py                         # Aplikasi Gradio Web UI (100% Lokal + Benchmark Realtime)
├── benchmark.py                   # Script benchmark performa otomatis
├── test_full_generation.py        # Script uji coba end-to-end mandiri
├── h3_split_blocks.py             # Modular pipeline diffusers (denoise + decode)
├── vsa_h3.py                      # Attention processor VSA-H3 dengan gate injection
├── vsa_kernel/                    # Triton kernel block-sparse attention
│   ├── __init__.py
│   ├── block_sparse_attn_triton.py
│   └── index.py
├── requirements.txt               # Daftar dependensi Python
└── README.md                      # Panduan lengkap
```

---

## 💡 Panduan Format Prompt MiniMax-H3

Untuk hasil video dan audio yang paling maksimal, gunakan format terstruktur:

```text
integrated_multimodal_description: [Shot 1] Cinematic, medium shot, camera pushes in ... <d>[English] Dialog spoken here.</d> [Shot 2] At 00:04.000, close-up ...
overall_soundscape: Suara alam, langkah kaki, angin berhembus, deburan ombak ...
non_diegetic_music: Alunan musik piano lembut dan akustik gitar tempo lambat ...
```
