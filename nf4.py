
# ================================================================
# CHATBIT: FP16 vs NF4 + DOUBLE QUANTIZATION
# Model: Qwen/Qwen2.5-3B-Instruct
# GPU: Tesla T4
# ================================================================

!pip install -q "transformers>=4.45,<5" accelerate bitsandbytes "huggingface-hub>=0.25,<2" pandas

import gc
import time
import torch
import numpy as np
import pandas as pd

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

assert torch.cuda.is_available(), "Enable GPU runtime first."

print("=" * 70)
print("CHATBIT MEMORY AND QUALITY BENCHMARK")
print("=" * 70)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

# ------------------------------------------------
# 1. TOKENIZER
# ------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ------------------------------------------------
# 2. TEST DATA
# Use the SAME held-out data for both configurations.
# Replace these examples with your actual banking dataset.
# ------------------------------------------------

test_documents = [
    """
    Bank employees must verify customer identity before accessing
    confidential customer information. Identity verification must
    follow the bank's approved security procedures.
    """,

    """
    Employees should always use the latest approved banking policy.
    Older circulars may contain outdated procedures and can create
    compliance risks and operational errors.
    """,

    """
    Employees who cannot access internal banking applications should
    verify their login credentials, check their network connection,
    and contact authorized IT support.
    """,

    """
    Customer financial information must only be accessed by employees
    with appropriate authorization. Unauthorized disclosure is prohibited.
    """
]

qa_data = [
    {
        "question": "Why must bank employees verify customer identity?",
        "context": "Employees must follow approved identity verification procedures to protect customer information.",
        "keywords": ["identity", "customer", "security", "unauthorized"]
    },
    {
        "question": "Why should employees use the latest approved policy?",
        "context": "Employees must follow the latest approved banking policies and circulars.",
        "keywords": ["latest", "policy", "compliance", "outdated"]
    },
    {
        "question": "What should an employee do if an internal banking application is inaccessible?",
        "context": "Employees should verify credentials, check network connectivity, and contact authorized IT support.",
        "keywords": ["credentials", "network", "IT", "support"]
    }
]

# ------------------------------------------------
# 3. CONFIGURATIONS
# ------------------------------------------------

configs = [
    {
        "name": "FP16 Baseline",
        "quantized": False
    },
    {
        "name": "NF4 + Double Quant",
        "quantized": True
    }
]

# ------------------------------------------------
# 4. LOAD MODEL
# ------------------------------------------------

def load_model(config):

    gc.collect()
    torch.cuda.empty_cache()

    if config["quantized"]:

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=quant_config,
            device_map="auto",
            attn_implementation="sdpa"
        )

    else:

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
            attn_implementation="sdpa"
        )

    model.eval()
    return model


# ------------------------------------------------
# 5. PERPLEXITY
# Full-sequence evaluation, without KV cache.
# ------------------------------------------------

def calculate_perplexity(model):

    total_loss = 0.0
    total_tokens = 0

    input_device = model.get_input_embeddings().weight.device

    with torch.inference_mode():

        for document in test_documents:

            inputs = tokenizer(
                document,
                return_tensors="pt"
            )

            input_ids = inputs["input_ids"].to(input_device)

            outputs = model(
                input_ids=input_ids,
                labels=input_ids,
                use_cache=False
            )

            token_count = input_ids.shape[1] - 1

            total_loss += outputs.loss.item() * token_count
            total_tokens += token_count

            del inputs, input_ids, outputs

    mean_loss = total_loss / total_tokens

    return float(np.exp(mean_loss))


# ------------------------------------------------
# 6. GENERATE ANSWER
# ------------------------------------------------

def generate_answer(model, question, context):

    prompt = f"""
You are ChatBit, a banking employee assistant.

Answer using only the supplied context.
If the context does not contain the answer, say you do not
have enough information.

Context:
{context}

Question:
{question}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    input_device = model.get_input_embeddings().weight.device

    inputs = {
        key: value.to(input_device)
        for key, value in inputs.items()
    }

    torch.cuda.synchronize()
    start = time.time()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id
        )

    torch.cuda.synchronize()
    latency = time.time() - start

    prompt_length = inputs["input_ids"].shape[1]

    new_tokens = outputs[0][prompt_length:]

    answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    token_count = len(new_tokens)

    speed = token_count / latency if latency > 0 else 0

    del inputs, outputs

    return answer, latency, token_count, speed


# ------------------------------------------------
# 7. KEYWORD COVERAGE
# Basic diagnostic, NOT true semantic accuracy.
# ------------------------------------------------

def keyword_coverage(answer, keywords):

    answer = answer.lower()

    matched = sum(
        1 for word in keywords
        if word.lower() in answer
    )

    return (matched / len(keywords)) * 100


# ------------------------------------------------
# 8. RUN BOTH EXPERIMENTS
# ------------------------------------------------

all_results = []
all_answers = {}

for config in configs:

    print("\n" + "=" * 70)
    print("EXPERIMENT:", config["name"])
    print("=" * 70)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = None

    try:

        start_load = time.time()

        model = load_model(config)

        torch.cuda.synchronize()

        load_time = time.time() - start_load

        memory_after_load = (
            torch.cuda.memory_allocated() / 1024**3
        )

        print("Model loaded successfully.")
        print("Loading time:", round(load_time, 2), "sec")
        print("GPU memory after load:",
              round(memory_after_load, 3), "GB")

        # Warm-up
        warmup = tokenizer(
            "Explain banking security.",
            return_tensors="pt"
        )

        warmup = {
            k: v.to(model.get_input_embeddings().weight.device)
            for k, v in warmup.items()
        }

        with torch.inference_mode():
            model.generate(
                **warmup,
                max_new_tokens=10,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id
            )

        del warmup
        torch.cuda.synchronize()

        # Perplexity
        print("\nCalculating perplexity...")

        ppl = calculate_perplexity(model)

        print("Perplexity:", round(ppl, 4))

        latencies = []
        speeds = []
        scores = []
        answers = []

        # Generate answers
        for i, item in enumerate(qa_data, start=1):

            answer, latency, tokens, speed = generate_answer(
                model,
                item["question"],
                item["context"]
            )

            score = keyword_coverage(
                answer,
                item["keywords"]
            )

            answers.append(answer)
            latencies.append(latency)
            speeds.append(speed)
            scores.append(score)

            print("\nQuestion:", i)
            print("Answer:", answer[:500])
            print("Latency:", round(latency, 3), "sec")
            print("Tokens/sec:", round(speed, 2))
            print("Keyword coverage:", round(score, 2), "%")

        torch.cuda.synchronize()

        peak_memory = (
            torch.cuda.max_memory_allocated() / 1024**3
        )

        all_answers[config["name"]] = answers

        all_results.append({
            "Configuration": config["name"],
            "Load Time (sec)": round(load_time, 2),
            "GPU After Load (GB)": round(memory_after_load, 3),
            "Peak GPU Memory (GB)": round(peak_memory, 3),
            "Perplexity": round(ppl, 4),
            "Avg Latency (sec)": round(np.mean(latencies), 3),
            "Avg Tokens/sec": round(np.mean(speeds), 2),
            "Keyword Coverage (%)": round(np.mean(scores), 2)
        })

    except Exception as error:

        print("EXPERIMENT FAILED:", type(error).__name__, str(error))

    finally:

        if model is not None:
            del model

        gc.collect()
        torch.cuda.empty_cache()


# ------------------------------------------------
# 9. FINAL COMPARISON
# ------------------------------------------------

if all_results:

    results_df = pd.DataFrame(all_results)

    print("\n" + "=" * 70)
    print("FINAL COMPARISON: FP16 vs NF4")
    print("=" * 70)

    display(results_df)

    results_df.to_csv(
        "chatbit_fp16_vs_nf4_results.csv",
        index=False
    )

    print("Saved: chatbit_fp16_vs_nf4_results.csv")

    # Compare generated answers side by side

    if len(all_answers) == 2:

        print("\nANSWER COMPARISON")

        for i, item in enumerate(qa_data):

            print("\nQuestion:", item["question"])

            for name in all_answers:

                print("\n", name)
                print(all_answers[name][i][:500])

else:

    print("No experiment completed successfully.")
