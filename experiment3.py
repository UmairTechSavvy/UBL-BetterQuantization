
# ============================================================
# EXPERIMENT 3: NF4 + DOUBLE QUANTIZATION + FP16 KV CACHE
# Model: Qwen2.5-VL-3B-Instruct
# Attention: SDPA
# ============================================================

!pip install -q -U transformers accelerate bitsandbytes qwen-vl-utils datasets

import torch
import time
import os
import gc
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig
)
from datasets import load_dataset
from qwen_vl_utils import process_vision_info

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEVICE = "cuda"

# ---------------- QUANTIZATION CONFIGURATION ----------------

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

# ---------------- MEMORY BASELINE ----------------

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

# ---------------- LOAD MODEL ----------------

start_load = time.time()

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=quant_config,
    torch_dtype=torch.float16,
    attn_implementation="sdpa",
    device_map="auto"
)

model.eval()

load_time = time.time() - start_load

torch.cuda.synchronize()
model_memory = torch.cuda.memory_allocated() / 1024**3

# ---------------- CHAT TEST ----------------

chat_messages = [
    {
        "role": "system",
        "content": "You are a helpful banking assistant."
    },
    {
        "role": "user",
        "content": "Explain the difference between a savings account and a current account."
    }
]

chat_text = processor.apply_chat_template(
    chat_messages,
    tokenize=False,
    add_generation_prompt=True
)

chat_inputs = processor(
    text=[chat_text],
    return_tensors="pt",
    padding=True
).to(DEVICE)

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

start = time.time()

with torch.inference_mode():
    chat_output = model.generate(
        **chat_inputs,
        max_new_tokens=150,
        do_sample=False,
        use_cache=True
    )

torch.cuda.synchronize()
chat_latency = time.time() - start

generated_tokens = chat_output.shape[1] - chat_inputs.input_ids.shape[1]
tokens_per_sec = generated_tokens / max(chat_latency, 1e-9)

chat_response = processor.batch_decode(
    chat_output[:, chat_inputs.input_ids.shape[1]:],
    skip_special_tokens=True
)[0]

peak_gpu = torch.cuda.max_memory_allocated() / 1024**3

# ---------------- PERPLEXITY TEST ----------------

print("\nCalculating WikiText-2 perplexity...")

dataset = load_dataset(
    "wikitext",
    "wikitext-2-raw-v1",
    split="test"
)

text_data = "\n".join(
    [x for x in dataset["text"] if x.strip()]
)

tokens = processor.tokenizer(
    text_data,
    return_tensors="pt"
).input_ids

seq_length = 512
losses = []

with torch.inference_mode():
    for i in range(0, tokens.shape[1] - seq_length, seq_length):
        input_ids = tokens[:, i:i + seq_length].to(DEVICE)

        outputs = model(
            input_ids=input_ids,
            labels=input_ids,
            use_cache=False
        )

        losses.append(outputs.loss.float().item())

        del outputs, input_ids

perplexity = torch.exp(
    torch.tensor(sum(losses) / len(losses))
).item()

# ---------------- OPTIONAL OCR TEST ----------------

IMAGE_PATH = None
# Example:
# IMAGE_PATH = "/content/bank_statement.png"

ocr_response = "OCR not tested"

if IMAGE_PATH and os.path.exists(IMAGE_PATH):

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": IMAGE_PATH},
                {
                    "type": "text",
                    "text": "Extract all visible text from this document accurately."
                }
            ]
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            use_cache=True
        )

    ocr_response = processor.batch_decode(
        output[:, inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )[0]

# ---------------- RESULTS ----------------

torch.cuda.synchronize()

print("\n" + "=" * 60)
print("EXPERIMENT 3 RESULTS")
print("=" * 60)

print(f"Configuration       : NF4 + Double Quantization")
print(f"Compute              : FP16")
print(f"KV Cache             : FP16 (standard dynamic cache)")
print(f"Attention            : SDPA")
print(f"Loading Time         : {load_time:.2f} sec")
print(f"Model GPU Memory     : {model_memory:.3f} GB")
print(f"Peak GPU Memory      : {peak_gpu:.3f} GB")
print(f"Chat Latency         : {chat_latency:.2f} sec")
print(f"Generated Tokens     : {generated_tokens}")
print(f"Tokens/sec           : {tokens_per_sec:.2f}")
print(f"Perplexity           : {perplexity:.4f}")

print("\nCHAT RESPONSE:\n", chat_response)
print("\nOCR RESPONSE:\n", ocr_response)
