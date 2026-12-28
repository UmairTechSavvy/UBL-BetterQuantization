
import gc
import os
import time
import math
import subprocess
import warnings

import torch
import pandas as pd

from PIL import Image
from google.colab import files
from jiwer import cer, wer

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    BitsAndBytesConfig
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

MAX_NEW_TOKENS = 1024
MAX_MODEL_LEN = 4096
MAX_PIXELS = 768 * 768
REPEATS = 3

results = []
ocr_outputs = {}

# ============================================================
# 2. GPU INFORMATION
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU not detected.")

print("=" * 70)
print("GPU INFORMATION")
print("=" * 70)

print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)
print("Compute capability:", torch.cuda.get_device_capability(0))
print(
    "Total GPU memory:",
    round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
    "GB"
)

# ============================================================
# 3. UPLOAD DOCUMENT IMAGE
# ============================================================

print("\nUpload your document image.")

uploaded = files.upload()

image_path = next(
    (
        name for name in uploaded
        if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
    ),
    None
)

if image_path is None:
    raise ValueError("Please upload a PNG, JPG, JPEG, or WEBP image.")

image = Image.open(image_path).convert("RGB")

print("Image:", image_path)
print("Image dimensions:", image.size)

# ============================================================
# 4. OPTIONAL GROUND-TRUTH TEXT
# ============================================================

ground_truth = None

answer = input(
    "\nDo you have the exact document transcription in a TXT file? (y/n): "
).strip().lower()

if answer == "y":

    gt_upload = files.upload()

    txt_file = next(
        (name for name in gt_upload if name.lower().endswith(".txt")),
        None
    )

    if txt_file:

        with open(txt_file, "r", encoding="utf-8") as f:
            ground_truth = f.read().strip()

        print("Ground truth loaded:", txt_file)

    else:
        print("No TXT file found. OCR accuracy will be N/A.")

# ============================================================
# 5. LOAD PROCESSOR AND PREPARE OCR INPUT
# ============================================================

print("\nLoading processor...")

processor = AutoProcessor.from_pretrained(
    MODEL,
    min_pixels=256 * 28 * 28,
    max_pixels=MAX_PIXELS
)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image
            },
            {
                "type": "text",
                "text": (
                    "Extract all text from this document accurately. "
                    "Preserve reading order, headings, paragraphs, "
                    "numbers, punctuation and tables. "
                    "Do not summarize or invent text. "
                    "Return only the extracted document text."
                )
            }
        ]
    }
]

prompt = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

# Transformers inputs
hf_inputs = processor(
    text=[prompt],
    images=[image],
    padding=True,
    return_tensors="pt"
)

# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def cleanup():

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_memory():

    try:

        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits"
            ],
            text=True
        ).strip().split(",")

        return round(float(output[0].strip()) / 1024, 3)

    except Exception:
        return None


def normalize_text(text):

    return " ".join(text.lower().split())


def ocr_metrics(reference, prediction):

    if not reference:

        return {
            "CER": None,
            "WER": None,
            "Character Accuracy (%)": None,
            "Word Accuracy (%)": None,
            "Exact Match (%)": None
        }

    ref = normalize_text(reference)
    pred = normalize_text(prediction)

    c = cer(ref, pred)
    w = wer(ref, pred)

    return {
        "CER": round(c, 4),
        "WER": round(w, 4),
        "Character Accuracy (%)": round(max(0, 1-c) * 100, 2),
        "Word Accuracy (%)": round(max(0, 1-w) * 100, 2),
        "Exact Match (%)": 100.0 if ref == pred else 0.0
    }


def perplexity_from_hf(model, generated):

    try:

        transition_scores = model.compute_transition_scores(
            generated.sequences,
            generated.scores,
            normalize_logits=True
        )

        valid_scores = transition_scores[0]

        valid_scores = valid_scores[
            torch.isfinite(valid_scores)
        ]

        if len(valid_scores) == 0:
            return None

        mean_logprob = valid_scores.float().mean().item()

        return round(math.exp(min(50, -mean_logprob)), 4)

    except Exception:
        return None


def perplexity_from_vllm(completion):

    try:

        values = []

        for token_id, token_logprobs in zip(
            completion.token_ids,
            completion.logprobs
        ):

            if token_logprobs is None:
                continue

            info = token_logprobs.get(token_id)

            if info is not None:
                values.append(info.logprob)

        if not values:
            return None

        return round(
            math.exp(min(50, -sum(values) / len(values))),
            4
        )

    except Exception:
        return None


# ============================================================
# 7. COMMON RESULT FUNCTION
# ============================================================

def make_result(
    name,
    framework,
    precision,
    kv_cache,
    loading_time,
    inference_times,
    token_counts,
    perplexities,
    prediction,
    peak_memory,
    gpu_memory_after
):

    median_time = float(pd.Series(inference_times).median())
    median_tokens = float(pd.Series(token_counts).median())

    valid_ppl = [x for x in perplexities if x is not None]

    average_ppl = (
        round(sum(valid_ppl) / len(valid_ppl), 4)
        if valid_ppl else None
    )

    quality = ocr_metrics(ground_truth, prediction)

    return {
        "Configuration": name,
        "Framework": framework,
        "Weights": precision,
        "KV Cache": kv_cache,
        "Loading Time (sec)": round(loading_time, 2),
        "Median Inference (sec)": round(median_time, 3),
        "Tokens/sec": round(
            median_tokens / median_time, 2
        ) if median_time else None,
        "Generated Tokens": int(median_tokens),
        "Perplexity": average_ppl,
        "Peak GPU Memory (GB)": peak_memory,
        "GPU Memory After (GB)": gpu_memory_after,
        **quality
    }


# ============================================================
# 8. TRANSFORMERS BENCHMARK
# ============================================================

def run_transformers_experiment(
    config_name,
    quantization=None
):

    print("\n" + "=" * 70)
    print("TRANSFORMERS:", config_name)
    print("=" * 70)

    cleanup()

    torch.cuda.reset_peak_memory_stats()

    memory_before = gpu_memory()

    # --------------------------------------------------------
    # MODEL CONFIGURATION
    # --------------------------------------------------------

    if quantization == "NF4":

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16
        )

        load_args = {
            "quantization_config": bnb_config,
            "torch_dtype": torch.float16,
            "device_map": "auto",
            "attn_implementation": "sdpa"
        }

        precision = "NF4 4-bit (FP16 compute)"

    else:

        load_args = {
            "torch_dtype": torch.float32,
            "device_map": "auto",
            "attn_implementation": "sdpa"
        }

        precision = "FP32"

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    start = time.perf_counter()

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL,
        **load_args
    )

    model.eval()

    loading_time = time.perf_counter() - start

    print("Loading time:", round(loading_time, 2), "sec")

    # --------------------------------------------------------
    # MOVE INPUTS
    # --------------------------------------------------------

    device = next(model.parameters()).device

    inputs = {
        k: v.to(device) if torch.is_tensor(v) else v
        for k, v in hf_inputs.items()
    }

    # --------------------------------------------------------
    # WARM-UP
    # --------------------------------------------------------

    print("Running warm-up...")

    with torch.inference_mode():

        model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False
        )

    # --------------------------------------------------------
    # REPEATED OCR
    # --------------------------------------------------------

    inference_times = []
    token_counts = []
    perplexities = []
    outputs = []

    for run in range(REPEATS):

        torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():

            generated = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True
            )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        input_length = inputs["input_ids"].shape[1]

        generated_ids = generated.sequences[:, input_length:]

        text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0].strip()

        count = generated_ids.shape[1]

        ppl = perplexity_from_hf(model, generated)

        inference_times.append(elapsed)
        token_counts.append(count)
        perplexities.append(ppl)
        outputs.append(text)

        print(
            f"Run {run + 1}: {elapsed:.2f} sec | "
            f"{count} tokens | PPL: {ppl}"
        )

        del generated

    prediction = outputs[-1]

    peak_memory = round(
        torch.cuda.max_memory_allocated() / 1e9, 3
    )

    memory_after = gpu_memory()

    print("\nOCR OUTPUT:\n")
    print(prediction)

    row = make_result(
        config_name,
        "Transformers",
        precision,
        "Standard",
        loading_time,
        inference_times,
        token_counts,
        perplexities,
        prediction,
        peak_memory,
        memory_after
    )

    del model
    del inputs
    cleanup()

    return row, prediction


# ============================================================
# 9. EXPERIMENT 1: FP32 BASELINE
# ============================================================

try:

    row, output = run_transformers_experiment(
        "FP32 Baseline",
        quantization=None
    )

    results.append(row)
    ocr_outputs["FP32 Baseline"] = output

except Exception as e:

    print("\nFP32 experiment failed:")
    print(repr(e))


# ============================================================
# 10. EXPERIMENT 2: NF4 QUANTIZATION
# ============================================================

try:

    row, output = run_transformers_experiment(
        "NF4 Quantization",
        quantization="NF4"
    )

    results.append(row)
    ocr_outputs["NF4 Quantization"] = output

except Exception as e:

    print("\nNF4 experiment failed:")
    print(repr(e))


# ============================================================
# 11. EXPERIMENT 3: FP32 + FP8 KV CACHE USING vLLM
# ============================================================

def run_vllm_experiment(kv_dtype):

    print("\n" + "=" * 70)
    print("vLLM EXPERIMENT: FP32 +", kv_dtype, "KV CACHE")
    print("=" * 70)

    cleanup()

    from vllm import LLM, SamplingParams

    start = time.perf_counter()

    llm = LLM(
        model=MODEL,
        dtype="float32",
        kv_cache_dtype=kv_dtype,
        gpu_memory_utilization=0.85,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=1,
        enforce_eager=True,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={
            "max_pixels": MAX_PIXELS
        }
    )

    loading_time = time.perf_counter() - start

    print("Loading time:", round(loading_time, 2), "sec")

    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_NEW_TOKENS,
        logprobs=1
    )

    request = {
        "prompt": prompt,
        "multi_modal_data": {
            "image": image
        }
    }

    # Warm-up
    llm.generate(
        [request],
        SamplingParams(temperature=0.0, max_tokens=16)
    )

    inference_times = []
    token_counts = []
    perplexities = []
    outputs = []

    for run in range(REPEATS):

        start = time.perf_counter()

        response = llm.generate(
            [request],
            sampling_params=sampling
        )

        elapsed = time.perf_counter() - start

        completion = response[0].outputs[0]

        text = completion.text.strip()
        count = len(completion.token_ids)

        ppl = perplexity_from_vllm(completion)

        inference_times.append(elapsed)
        token_counts.append(count)
        perplexities.append(ppl)
        outputs.append(text)

        print(
            f"Run {run + 1}: {elapsed:.2f} sec | "
            f"{count} tokens | PPL: {ppl}"
        )

    prediction = outputs[-1]

    # vLLM manages GPU memory independently.
    # nvidia-smi is used for total device usage.
    memory_after = gpu_memory()

    print("\nOCR OUTPUT:\n")
    print(prediction)

    row = make_result(
        "FP32 + " + kv_dtype.upper() + " KV Cache",
        "vLLM",
        "FP32",
        kv_dtype,
        loading_time,
        inference_times,
        token_counts,
        perplexities,
        prediction,
        None,
        memory_after
    )

    del llm
    cleanup()

    return row, prediction


# ============================================================
# 12. RUN FP32 + STANDARD KV AND FP8 KV
# ============================================================

# Standard KV cache in vLLM for a fairer same-engine comparison.
try:

    row, output = run_vllm_experiment("auto")

    results.append(row)
    ocr_outputs["vLLM FP32 Standard KV"] = output

except Exception as e:

    print("\nvLLM standard KV experiment failed:")
    print(repr(e))


# FP8 KV cache
try:

    row, output = run_vllm_experiment("fp8")

    results.append(row)
    ocr_outputs["vLLM FP32 FP8 KV"] = output

except Exception as e:

    print("\nvLLM FP8 KV experiment failed or unsupported:")
    print(repr(e))


# ============================================================
# 13. FP8 WEIGHTS COMPATIBILITY
# ============================================================

capability = torch.cuda.get_device_capability(0)

print("\n" + "=" * 70)
print("FP8 WEIGHTS COMPATIBILITY")
print("=" * 70)

if capability[0] < 8:

    print(
        "FP8 W8A8 weight inference is not included: "
        "T4 does not provide native FP8 Tensor Core support."
    )

else:

    print(
        "Newer GPU detected. A compatible FP8 checkpoint "
        "and backend must still be selected."
    )


# ============================================================
# 14. FINAL RESULTS TABLE
# ============================================================

print("\n" + "=" * 100)
print("FINAL OCR GPU MEMORY OPTIMIZATION BENCHMARK")
print("=" * 100)

if results:

    df = pd.DataFrame(results)

    display(df)

    df.to_csv(
        "qwen_vl_ocr_benchmark.csv",
        index=False
    )

    with open(
        "qwen_vl_ocr_outputs.txt",
        "w",
        encoding="utf-8"
    ) as f:

        for name, text in ocr_outputs.items():

            f.write("\n" + "=" * 70 + "\n")
            f.write(name + "\n")
            f.write("=" * 70 + "\n")
            f.write(text + "\n")

    print("\nSaved:")
    print("1. qwen_vl_ocr_benchmark.csv")
    print("2. qwen_vl_ocr_outputs.txt")

else:

    print("No experiments completed successfully.")

print("\nBENCHMARK FINISHED.")