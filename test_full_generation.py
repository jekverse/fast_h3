import os
import time
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

MODEL_REPO = "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree"
device = torch.device("cuda")

def lower_duration_floor(seconds: float = 2.0) -> None:
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
    MiniMaxH3ModularPipeline.min_duration = property(lambda self: float(seconds))

lower_duration_floor(2.0)

print("==================================================", flush=True)
print("1. Loading Tokenizer & Processor...", flush=True)
from transformers import Qwen2TokenizerFast, Qwen3VLProcessor, Qwen3VLForConditionalGeneration
tokenizer = Qwen2TokenizerFast.from_pretrained(MODEL_REPO, subfolder="tokenizer")
processor = Qwen3VLProcessor.from_pretrained(MODEL_REPO, subfolder="processor")

print("2. Loading Text Encoder (Permanent CPU bfloat16 - 0 MB VRAM)...", flush=True)
t0 = time.time()
text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_REPO,
    subfolder="text_encoder",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    device_map="cpu",
)
print(f"Text Encoder loaded in {time.time() - t0:.1f}s", flush=True)

print("3. Loading FastH3 Generator Pipeline on CUDA...", flush=True)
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
print(f"FastH3 Generator Pipeline loaded on CUDA! Resident VRAM: {torch.cuda.memory_allocated() / (1024**3):.2f} GB", flush=True)

# Test Prompt Encoding on CPU
prompt = "A cute fluffy red panda eating fresh green bamboo in a peaceful misty forest at sunrise, crisp morning birdsong and crunchy bamboo chewing sounds"
print(f"\n4. Encoding Prompt on CPU: \"{prompt}\"...", flush=True)
t_enc_start = time.time()
token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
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

print(f"CPU text encoding completed in {time.time() - t_enc_start:.2f}s! prompt_embeds: {prompt_embeds.shape}", flush=True)

# Run Generation: 960x544, 124 frames (5.2s)
print("\n5. Running 4-Step Denoising & Video Decoding on RTX PRO 6000 (960x544, 124 frames)...", flush=True)
t_gen_start = time.time()
torch.cuda.reset_peak_memory_stats()

state = pipe(
    prompt_embeds=prompt_embeds,
    text_token_tags=text_token_tags,
    height=544,
    width=960,
    num_frames=124,
    num_inference_steps=5,
    generator=torch.Generator("cpu").manual_seed(42),
)

gen_time = time.time() - t_gen_start
peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
print(f"🎉 Generation completed in {gen_time:.2f}s! Peak VRAM: {peak_vram:.2f} GB", flush=True)

# Save Video Output
from diffusers.utils import encode_video
output_path = "/root/fast_h3/test_output.mp4"
frames = state.get("videos")[0]
audio = state.get("audio")[0].cpu()
sampling_rate = state.get("sampling_rate")
encode_video(frames, fps=24, output_path=output_path, audio=audio, audio_sample_rate=sampling_rate)
print(f"Video berhasil dibuat dan disimpan di: {output_path} (Ukuran: {os.path.getsize(output_path)} bytes)", flush=True)
print("==================================================", flush=True)
