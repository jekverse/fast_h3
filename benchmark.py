"""FastH3 Benchmark Suite — RTX PRO 6000 Blackwell (96 GB VRAM)

Benchmark performa FastH3 (MiniMax-H3 4-step VSA) di berbagai resolusi.
"""

import os
import time
import torch
from tabulate import tabulate

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

MODEL_REPO = "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree"
device = torch.device("cuda")

def lower_duration_floor(seconds: float = 2.0) -> None:
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
    MiniMaxH3ModularPipeline.min_duration = property(lambda self: float(seconds))

lower_duration_floor(2.0)

print("=" * 60, flush=True)
print("🚀 Memulai FastH3 Performance Benchmark", flush=True)
print("GPU: NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)", flush=True)
print("=" * 60, flush=True)

# 1. Load Text Encoder on CPU
print("1. Memuat Tokenizer & Text Encoder di CPU...", flush=True)
from transformers import Qwen2TokenizerFast, Qwen3VLProcessor, Qwen3VLForConditionalGeneration
tokenizer = Qwen2TokenizerFast.from_pretrained(MODEL_REPO, subfolder="tokenizer")
processor = Qwen3VLProcessor.from_pretrained(MODEL_REPO, subfolder="processor")
text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_REPO,
    subfolder="text_encoder",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    device_map="cpu",
)

# 2. Load Pipeline on CUDA
print("2. Memuat FastH3 Transformer & VAE di CUDA GPU...", flush=True)
from diffusers import ComponentsManager
from h3_split_blocks import MiniMaxH3GeneratorBlocks
import vsa_h3

vsa_h3.add_gate_compress_modules()
manager = ComponentsManager()
blocks = MiniMaxH3GeneratorBlocks()
pipe = blocks.init_pipeline(MODEL_REPO, components_manager=manager, collection="fasth3")
pipe.load_components(dtype=torch.bfloat16)
vsa_h3.install(pipe.transformer, sparsity=0.9)
pipe.to("cuda")
print(f"Pipeline siap! Resident VRAM: {torch.cuda.memory_allocated() / (1024**3):.2f} GB\n", flush=True)

# Benchmark test prompt
test_prompt = "A cute fluffy red panda eating fresh green bamboo in a peaceful misty forest at sunrise, crisp morning birdsong and crunchy bamboo chewing sounds"

# Text Encoding Benchmark
t_enc_start = time.time()
token_ids = tokenizer(test_prompt, add_special_tokens=False)["input_ids"]
input_ids = torch.tensor([token_ids], dtype=torch.long, device="cpu")
mm_token_type_ids = torch.tensor(processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device="cpu")

with torch.no_grad():
    outputs = text_encoder.model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        mm_token_type_ids=mm_token_type_ids,
        use_cache=False,
        output_hidden_states=True,
    )
    prompt_embeds = outputs.hidden_states[50].to(device="cuda", dtype=torch.bfloat16)
    text_token_tags = torch.ones(len(token_ids), dtype=torch.long, device="cpu")

t_enc = time.time() - t_enc_start
print(f"📝 Text Encoding Time: {t_enc:.2f}s ({len(token_ids)} tokens)\n", flush=True)

# Configurations to Benchmark
BENCHMARKS = [
    ("960x544 · 16:9 fast", 544, 960, 124),
    ("1024x576 · 16:9 fast", 576, 1024, 124),
    ("1280x704 · 16:9", 704, 1280, 124),
    ("1344x768 · 16:9 full", 768, 1344, 124),
]

results = []

for name, height, width, num_frames in BENCHMARKS:
    print(f"▶ Benchmarking {name} ({width}x{height}, {num_frames} frames)...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    t_start = time.time()
    with torch.no_grad():
        state = pipe(
            prompt_embeds=prompt_embeds,
            text_token_tags=text_token_tags,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=5,
            generator=torch.Generator("cpu").manual_seed(42),
        )
    gen_time = time.time() - t_start
    peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
    total_time = t_enc + gen_time
    per_step = gen_time / 4.0
    
    results.append({
        "Resolusi": name,
        "Dimensi": f"{width}x{height}",
        "Durasi Video": f"{num_frames / 24:.2f}s ({num_frames} f)",
        "Text Encode": f"{t_enc:.2f}s",
        "Denoise + Decode": f"{gen_time:.2f}s",
        "Waktu per Step": f"{per_step:.2f}s/step",
        "⏱️ Total Waktu": f"{total_time:.2f}s",
        "Peak VRAM": f"{peak_vram:.2f} GB",
    })
    print(f"  ✓ Selesai dalam {total_time:.2f}s (Denoise: {gen_time:.2f}s | Step: {per_step:.2f}s | VRAM: {peak_vram:.2f} GB)\n", flush=True)

# Print Summary Table
headers = ["Resolusi", "Dimensi", "Durasi Video", "Text Encode", "Denoise+Decode", "Per Step", "⏱️ Total Waktu", "Peak VRAM"]
table_data = [[r[h] for h in headers] for r in results]

print("=" * 80, flush=True)
print("📊 TABEL HASIL BENCHMARK LENGKAP FASTH3 (RTX PRO 6000 BLACKWELL)", flush=True)
print("=" * 80, flush=True)
try:
    print(tabulate(table_data, headers=headers, tablefmt="github"), flush=True)
except Exception:
    for r in results:
        print(r, flush=True)
print("=" * 80, flush=True)
