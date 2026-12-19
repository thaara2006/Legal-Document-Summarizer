import time
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


print("=" * 65)
print("VERIFYING QWEN2.5-0.5B-INSTRUCT")
print("=" * 65)

print(
    f"[INFO] PyTorch version: {torch.__version__}"
)

print(
    f"[INFO] CUDA available: "
    f"{torch.cuda.is_available()}"
)

if torch.cuda.is_available():

    print(
        f"[INFO] GPU: "
        f"{torch.cuda.get_device_name(0)}"
    )

    device = "cuda"

else:

    print("[INFO] GPU: None")

    device = "cpu"

print(f"[INFO] Device: {device}")


# ============================================================
# LOAD MODEL
# ============================================================

print(
    f"[INFO] Loading model: {MODEL_ID}"
)

start = time.time()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float32,
    low_cpu_mem_usage=True
)

model.to(device)
model.eval()

load_time = time.time() - start

print(
    "[INFO] Model loaded successfully."
)

print(
    "[INFO] Dtype: torch.float32"
)

print(
    "[INFO] Quantization: None"
)

print(
    f"[TIME] Model loading: "
    f"{load_time:.2f} seconds"
)


# ============================================================
# TEST GENERATION
# ============================================================

messages = [
    {
        "role": "system",
        "content": (
            "You are a legal document summarization "
            "assistant. Use only the supplied information. "
            "Do not invent facts."
        )
    },
    {
        "role": "user",
        "content": (
            "Summarize this legal statement concisely: "
            "The High Court dismissed the appeal because "
            "the appellant's appointment as Head Clerk was "
            "made after the authority to make such appointments "
            "had been removed by an amendment."
        )
    }
]


prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)


inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}


print("[INFO] Generating test output...")

start = time.time()

with torch.no_grad():

    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id
    )

generation_time = (
    time.time() - start
)


input_length = (
    inputs["input_ids"].shape[1]
)

generated_tokens = (
    outputs[0][input_length:]
)

result = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
).strip()


print()
print("=" * 65)
print("VERIFICATION RESULT")
print("=" * 65)

print(
    f"Model Loading Status : SUCCESS"
)

print(
    f"Model                : {MODEL_ID}"
)

print(
    f"Device               : {device}"
)

print(
    f"Generation Time      : "
    f"{generation_time:.2f} seconds"
)

print()
print("Generated Output:")
print(result)

print()
print("=" * 65)