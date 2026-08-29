"""FastH3 v1 (VSA) — 100% Fully Local Standalone Edition.

Generasi Video + Synchronized Audio MiniMax-H3 dalam 4 Langkah Denoising.
- 100% Full Lokal (Tanpa Token HF & Tanpa Koneksi ke HF Spaces)
- Model: FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree
- Text Encoder: Qwen3-VL Lokal di Host RAM / CPU (0 MB VRAM overhead)
- Transformer & VAE: FastH3 DiT + Triton Block-Sparse Attention di CUDA GPU RTX PRO 6000
"""

from __future__ import annotations

import os
import tempfile
import time
import traceback
import torch
import gradio as gr

# PyTorch CUDA Memory Allocation Optimization
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Model Constants
MODEL_REPO = os.environ.get("H3_MODEL_REPO", "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree")
BASE_REPO = "MiniMaxAI/MiniMax-H3"
ATTENTION = os.environ.get("H3_ATTENTION", "vsa").lower()
VSA_SPARSITY = float(os.environ.get("H3_VSA_SPARSITY", "0.9"))

# 5 sigma grid points -> 4 transformer forwards at t = 999, 749, 500, 250
SIGMA_GRID_POINTS = 5
NUM_FORWARDS = SIGMA_GRID_POINTS - 1

CANVASES = {
    # 16:9
    "960x544 · 16:9 fast": (544, 960),
    "1024x576 · 16:9 fast": (576, 1024),
    "1152x640 · 16:9": (640, 1152),
    "1280x704 · 16:9": (704, 1280),
    "1344x768 · 16:9 full": (768, 1344),
    # 9:16
    "544x960 · 9:16 fast": (960, 544),
    "640x1152 · 9:16": (1152, 640),
    "768x1344 · 9:16 full": (1344, 768),
    # 1:1
    "544x544 · 1:1 fast": (544, 544),
    "768x768 · 1:1 full": (768, 768),
    "1024x1024 · 1:1 max": (1024, 1024),
    # 4:3 / 3:4
    "768x576 · 4:3 fast": (576, 768),
    "1024x768 · 4:3 full": (768, 1024),
    "576x768 · 3:4 fast": (768, 576),
    "768x1024 · 3:4 full": (1024, 768),
    # 21:9
    "1152x512 · 21:9 fast": (512, 1152),
    "1536x672 · 21:9 full": (672, 1536),
}

DEFAULT_CANVAS = "1344x768 · 16:9 full"
DEFAULT_DURATION = 5
FPS, FRAMES_PER_CHUNK, LATENTS_PER_CHUNK = 24, 17, 5
MIN_UI_DURATION, MAX_UI_DURATION = 2, 20


def snap_frames(seconds: float) -> int:
    frames = max(1, round(float(seconds) * FPS))
    while frames % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK:
        frames += 1
    return frames


def set_duration_limits(min_seconds: float = MIN_UI_DURATION, max_seconds: float = MAX_UI_DURATION) -> None:
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
    MiniMaxH3ModularPipeline.min_duration = property(lambda self: float(min_seconds))
    MiniMaxH3ModularPipeline.max_duration = property(lambda self: float(max_seconds))


# Global Pipeline & Model References
PIPE = None
MANAGER = None
TOKENIZER = None
PROCESSOR = None
TEXT_ENCODER = None
LOAD_ERROR: str | None = None
LOADED_IN: float | None = None
VSA_BLOCKS = 0
VSA_GATES = 0


def load_text_encoder():
    """Load Qwen3-VL tokenizer, processor, and text encoder on CPU."""
    global TOKENIZER, PROCESSOR, TEXT_ENCODER
    if TOKENIZER is None:
        print("[FastH3] Memuat Tokenizer & Processor...", flush=True)
        from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
        TOKENIZER = Qwen2TokenizerFast.from_pretrained(MODEL_REPO, subfolder="tokenizer")
        PROCESSOR = Qwen3VLProcessor.from_pretrained(MODEL_REPO, subfolder="processor")

    if TEXT_ENCODER is None:
        print("[FastH3] Memuat Qwen3-VL Text Encoder (~62 GB di CPU RAM)...", flush=True)
        from transformers import Qwen3VLForConditionalGeneration
        t0 = time.time()
        TEXT_ENCODER = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_REPO,
            subfolder="text_encoder",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )
        print(f"[FastH3] Text Encoder siap dalam {time.time() - t0:.1f}s!", flush=True)


def encode_local(prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prompt into prompt_embeds (layer 50) and text_token_tags on CPU with 0 MB VRAM."""
    load_text_encoder()

    token_ids = TOKENIZER(prompt, add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([token_ids], dtype=torch.long, device="cpu")
    mm_token_type_ids = torch.tensor(
        PROCESSOR.create_mm_token_type_ids([token_ids]), dtype=torch.long, device="cpu"
    )

    t0 = time.time()
    with torch.no_grad():
        outputs = TEXT_ENCODER.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            mm_token_type_ids=mm_token_type_ids,
            use_cache=False,
            output_hidden_states=True,
        )
        # prompt_embeds on CUDA, text_token_tags on CPU (required by diffusers build_packed_sequence)
        prompt_embeds = outputs.hidden_states[50].to(device="cuda", dtype=torch.bfloat16)
        text_token_tags = torch.ones(len(token_ids), dtype=torch.long, device="cpu")

    print(f"[FastH3] Local prompt encode selesai dalam {time.time() - t0:.2f}s ({len(token_ids)} tokens)", flush=True)
    return prompt_embeds, text_token_tags


def load_models() -> str | None:
    """Load the FastH3 denoising transformer + VAEs on CUDA & Text Encoder on CPU."""
    global PIPE, MANAGER, LOAD_ERROR, LOADED_IN, VSA_BLOCKS, VSA_GATES

    if PIPE is not None or LOAD_ERROR is not None:
        return LOAD_ERROR

    started = time.time()
    try:
        from diffusers import ComponentsManager
        from h3_split_blocks import MiniMaxH3GeneratorBlocks

        set_duration_limits(2.0, 20.0)
        if ATTENTION == "vsa":
            import vsa_h3
            vsa_h3.add_gate_compress_modules()

        # Load generator components (Transformer + VAEs) on CUDA
        manager = ComponentsManager()
        blocks = MiniMaxH3GeneratorBlocks()
        print(f"[FastH3] Memuat Transformer & VAEs dari {MODEL_REPO} ...", flush=True)
        pipe = blocks.init_pipeline(MODEL_REPO, components_manager=manager, collection="fasth3")
        pipe.load_components(dtype=torch.bfloat16)

        if ATTENTION == "vsa":
            VSA_BLOCKS, VSA_GATES = vsa_h3.install(pipe.transformer, sparsity=VSA_SPARSITY)
            print(f"[FastH3] VSA-H3 aktif pada {VSA_BLOCKS} blocks, {VSA_GATES} trained gates", flush=True)
        else:
            pipe.transformer.set_attention_backend(ATTENTION)

        print("[FastH3] Menempatkan FastH3 Generator ke CUDA GPU...", flush=True)
        pipe.to("cuda")
        print(f"[FastH3] Resident VRAM: {torch.cuda.memory_allocated() / (1024**3):.2f} GB", flush=True)

        # Load Text Encoder on CPU
        load_text_encoder()

        PIPE, MANAGER = pipe, manager
        LOADED_IN = time.time() - started
        print(f"[FastH3] Semua Model Siap Digunakan dalam {LOADED_IN:.0f}s!", flush=True)
    except Exception as error:
        traceback.print_exc()
        LOAD_ERROR = (
            f"**Gagal memuat model**: `{type(error).__name__}: {error}`"
        )
    return LOAD_ERROR


def status() -> str:
    if LOAD_ERROR:
        return LOAD_ERROR
    if PIPE is None:
        return f"Memuat model FastH3 lokal (~142 GB total). Cek log terminal."
    attention = (
        f"**VSA-H3** block-sparse (90% sparsity, {VSA_BLOCKS} blocks, {VSA_GATES} trained gates)"
        if ATTENTION == "vsa" else f"dense `{ATTENTION}`"
    )
    return (
        f"🟢 **100% Full Lokal Aktif** · FastH3 Transformer + VAEs + Qwen3-VL Text Encoder **bfloat16 unquantized** · "
        f"{NUM_FORWARDS} forwards (5 sigma grid) · {attention} · loaded in {LOADED_IN:.0f}s"
    )


def _generate(prompt_embeds: torch.Tensor, text_token_tags: torch.Tensor, height: int, width: int, num_frames: int, seed: int):
    torch.cuda.reset_peak_memory_stats()
    state = PIPE(
        prompt_embeds=prompt_embeds,
        text_token_tags=text_token_tags,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=SIGMA_GRID_POINTS,
        generator=torch.Generator("cpu").manual_seed(int(seed)),
    )
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"[FastH3] Peak GPU VRAM: {peak:.2f} GB", flush=True)
    return state.get("videos")[0], state.get("audio")[0].cpu(), state.get("sampling_rate")


def generate(
    prompt: str,
    canvas: str = DEFAULT_CANVAS,
    duration: float = DEFAULT_DURATION,
    seed: int = 42,
    progress=gr.Progress(track_tqdm=True),
):
    if PIPE is None and LOAD_ERROR is None:
        load_models()
    if LOAD_ERROR:
        raise gr.Error(LOAD_ERROR)
    if PIPE is None:
        raise gr.Error("Model FastH3 masih dalam proses memuat.")
    if not prompt or not prompt.strip():
        raise gr.Error("Mohon masukkan prompt teks.")

    from diffusers.utils import encode_video

    height, width = CANVASES[canvas]
    num_frames = snap_frames(duration)

    overall_start = time.time()

    progress(0.0, desc="Encoding prompt teks secara lokal (Qwen3-VL)...")
    t0 = time.time()
    prompt_embeds, text_token_tags = encode_local(prompt.strip())
    encode_time = time.time() - t0

    progress(0.2, desc=f"Menjalankan {NUM_FORWARDS} transformer forward passes ({width}x{height}, {num_frames} frames)...")
    started = time.time()
    torch.cuda.reset_peak_memory_stats()
    frames, audio, sampling_rate = _generate(prompt_embeds, text_token_tags, height, width, num_frames, seed)
    generate_seconds = time.time() - started
    peak_vram = torch.cuda.max_memory_allocated() / (1024**3)

    directory = os.path.join(tempfile.gettempdir(), "fasth3-outputs")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"fasth3-{int(time.time() * 1000)}.mp4")
    encode_video(frames, fps=FPS, output_path=path, audio=audio, audio_sample_rate=sampling_rate)

    total_time = time.time() - overall_start
    per_step = generate_seconds / NUM_FORWARDS

    report = f"""
### ⏱️ Hasil Benchmark Generasi Video
- **⏱️ Total Waktu Generasi:** **`{total_time:.2f} detik`**
- **⚡ Kecepatan Denoise:** **`{per_step:.2f} detik / step`** ({NUM_FORWARDS} forwards)
- **📝 Text Encoding (CPU):** **`{encode_time:.2f} detik`** ({prompt_embeds.shape[1]} tokens)
- **🎬 Denoise + VAE Decode (GPU):** **`{generate_seconds:.2f} detik`**
- **🖥️ Peak GPU VRAM:** **`{peak_vram:.2f} GB / 96 GB`**
- **📐 Format:** **`{width}x{height}`** · `{num_frames}` frames (`{num_frames / FPS:.2f} detik`) · `{FPS} fps` · Seed `{int(seed)}`
"""
    print(f"[FastH3] Selesai: Total {total_time:.2f}s (Encode {encode_time:.2f}s | Denoise {generate_seconds:.2f}s | VRAM {peak_vram:.2f}GB)", flush=True)
    return path, report


INTRO = f"""# 🎬 FastH3 v1 (VSA) — 100% Full Lokal (MiniMax-H3 4-Step)

<div>
  <a href="https://huggingface.co/{MODEL_REPO}" target="_blank" rel="noopener"><strong>[ Model Weights ]</strong></a> &nbsp;
  <a href="https://github.com/hao-ai-lab/FastVideo" target="_blank" rel="noopener"><strong>[ FastVideo Repo ]</strong></a> &nbsp;
  <a href="https://huggingface.co/{BASE_REPO}" target="_blank" rel="noopener"><strong>[ Base Model ]</strong></a>
</div>

**Mode 100% Full Lokal Aktif:** Seluruh proses (Text Encoding, Denoising 4-Step VSA, dan Decoding Video+Audio) dijalankan secara mandiri di server lokal Anda tanpa token API dan tanpa koneksi ke Hugging Face Spaces.
"""

FORMAT_NOTE = """MiniMax-H3 bekerja maksimal jika prompt diformat secara terstruktur:

```text
integrated_multimodal_description: [Shot 1] Cinematic, medium shot, camera pushes in ... <d>[English] Dialog spoken here.</d> [Shot 2] At 00:04.000, close-up ...
overall_soundscape: Suara alam, langkah kaki, angin berhembus, deburan ombak ...
non_diegetic_music: Alunan musik piano lembut dan akustik gitar tempo lambat ...
```
"""

GUIDE_CASE_1 = (
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium-wide shot frames a baker opening "
    "the shutters of a small street bakery before sunrise. The camera pushes in with small amplitude at slow speed "
    "as the middle-aged baker with a calm, slightly raspy voice (S1) places a fresh loaf on the wooden counter and "
    "says: <d>[English] First batch of the morning.</d> [Shot 2] At 00:05.000, the camera cuts to a close-up of "
    "steam rising from the sliced bread while the baker's final words carry over from the previous shot.\n\n"
    "overall_soundscape: Wooden shutters scrape open over a quiet street as trays clink softly inside the bakery. "
    "The doorbell rings once, followed by light footsteps and the crisp sound of bread being sliced.\n\n"
    "non_diegetic_music: A soft acoustic-guitar pattern at a moderate tempo, joined by sparse upright-bass notes and "
    "a gentle fade at the end."
)

CSS = """
.main.fillable {max-width: 1250px !important}
.dark .gradio-container { color: var(--body-text-color); }
"""

with gr.Blocks(title="FastH3 v1 (VSA) 100% Full Lokal") as demo:
    gr.Markdown(INTRO)

    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(
                label="Prompt Teks",
                lines=6,
                placeholder="Masukkan prompt deskripsi video, soundscape, dan musik...",
                value="A cute fluffy red panda eating fresh green bamboo in a peaceful misty forest at sunrise, crisp morning birdsong and crunchy bamboo chewing sounds",
            )
            run = gr.Button("🎬 Generate Video + Audio", variant="primary")
            with gr.Accordion("Pengaturan Resolusi & Durasi", open=True):
                canvas = gr.Dropdown(label="Canvas / Resolusi", choices=list(CANVASES), value=DEFAULT_CANVAS)
                duration = gr.Slider(
                    label="Durasi (detik)",
                    minimum=MIN_UI_DURATION,
                    maximum=MAX_UI_DURATION,
                    step=1,
                    value=DEFAULT_DURATION,
                )
                seed = gr.Number(label="Seed", value=42, precision=0)

        with gr.Column():
            video = gr.Video(label="Hasil Video + Soundtrack")
            report = gr.Markdown()

    with gr.Accordion("Panduan Format Prompt MiniMax-H3", open=False):
        gr.Markdown(FORMAT_NOTE)
    banner = gr.Markdown()

    gr.Examples(
        examples=[
            [
                "A cute fluffy red panda eating fresh green bamboo in a peaceful misty forest at sunrise, crisp morning birdsong and crunchy bamboo chewing sounds",
                "960x544 · 16:9 fast",
                5,
            ],
            [
                "A red fox trotting through a snowy pine forest at dawn, snow crunching underfoot, soft acoustic melody in background",
                "960x544 · 16:9 fast",
                5,
            ],
            [GUIDE_CASE_1, "1344x768 · 16:9 full", 5],
        ],
        inputs=[prompt, canvas, duration],
        outputs=[video, report],
        fn=generate,
        cache_examples=False,
    )

    run.click(
        generate,
        [prompt, canvas, duration, seed],
        [video, report],
        api_name="generate",
    )
    demo.load(status, None, banner, api_name="status")


if __name__ == "__main__":
    print("[FastH3] Memulai inisialisasi model FastH3 100% Full Lokal...")
    load_models()

    server_name = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    share = os.environ.get("GRADIO_SHARE", "False").lower() in ("true", "1")

    print(f"[FastH3] Membuka Gradio server di http://{server_name}:{server_port} (share={share})")
    demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        theme=gr.themes.Citrus(),
        css=CSS,
        show_error=True,
    )
