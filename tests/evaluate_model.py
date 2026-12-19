import json
import os
import time
import glob

import torch
import evaluate

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "./fine_tuned_legal_model"

TEST_JUDGEMENT_DIR = "./dataset/IN-Abs/test-data/judgement"
TEST_SUMMARY_DIR = "./dataset/IN-Abs/test-data/summary"

OUTPUT_FILE = "evaluation_results.json"

MAX_INPUT_LENGTH = 384
MAX_OUTPUT_LENGTH = 96

# Keep evaluation consistent with your existing results
NUM_TEST_SAMPLES = 10

# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("LOADING FINE-TUNED LEGAL SUMMARIZATION MODEL")
print("=" * 60)

print("Model path:", MODEL_PATH)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_PATH
)

model = model.to(device)
model.eval()

print("Model loaded successfully.")
print("Device:", device)

# ============================================================
# MODEL PARAMETERS
# ============================================================

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

# ============================================================
# MODEL SIZE
# ============================================================

model_size_mb = sum(
    os.path.getsize(
        os.path.join(root, file)
    )
    for root, _, files in os.walk(MODEL_PATH)
    for file in files
) / (1024 * 1024)

# ============================================================
# FIND TEST DOCUMENTS
# ============================================================

judgement_files = sorted(
    glob.glob(
        os.path.join(
            TEST_JUDGEMENT_DIR,
            "*.txt"
        )
    )
)

summary_files = sorted(
    glob.glob(
        os.path.join(
            TEST_SUMMARY_DIR,
            "*.txt"
        )
    )
)

print("\nAvailable test judgments:", len(judgement_files))
print("Available reference summaries:", len(summary_files))

if len(judgement_files) == 0:
    raise FileNotFoundError(
        f"No judgment files found in: {TEST_JUDGEMENT_DIR}"
    )

if len(summary_files) == 0:
    raise FileNotFoundError(
        f"No summary files found in: {TEST_SUMMARY_DIR}"
    )

# ============================================================
# MATCH JUDGMENT AND SUMMARY FILES
# ============================================================

summary_lookup = {
    os.path.basename(path): path
    for path in summary_files
}

test_pairs = []

for judgment_path in judgement_files:

    filename = os.path.basename(judgment_path)

    matching_summary = summary_lookup.get(filename)

    if matching_summary is not None:

        test_pairs.append(
            (
                judgment_path,
                matching_summary
            )
        )

# ============================================================
# LIMIT TO 10 TEST DOCUMENTS
# ============================================================

test_pairs = test_pairs[:NUM_TEST_SAMPLES]

if len(test_pairs) == 0:
    raise RuntimeError(
        "No matching judgment-summary file pairs were found."
    )

print(
    f"\nEvaluating {len(test_pairs)} matched test documents."
)

# ============================================================
# LOAD ROUGE
# ============================================================

rouge = evaluate.load("rouge")

predictions = []
references = []

input_word_counts = []
output_word_counts = []

inference_times = []

# ============================================================
# EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("RUNNING MODEL EVALUATION")
print("=" * 60)

for index, (judgment_path, summary_path) in enumerate(
    test_pairs
):

    # --------------------------------------------------------
    # Read judgment
    # --------------------------------------------------------

    with open(
        judgment_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        source_text = f.read().strip()

    # --------------------------------------------------------
    # Read reference summary
    # --------------------------------------------------------

    with open(
        summary_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        reference_summary = f.read().strip()

    # --------------------------------------------------------
    # Input word count
    # --------------------------------------------------------

    input_words = len(
        source_text.split()
    )

    input_word_counts.append(
        input_words
    )

    # --------------------------------------------------------
    # Tokenize
    # --------------------------------------------------------

    inputs = tokenizer(
        source_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # --------------------------------------------------------
    # Generate summary
    # --------------------------------------------------------

    start_time = time.perf_counter()

    with torch.no_grad():

        output = model.generate(
    **inputs,
    max_length=MAX_OUTPUT_LENGTH,
    num_beams=4,
    length_penalty=1.0,
    early_stopping=True
)

    end_time = time.perf_counter()

    inference_time = (
        end_time - start_time
    )

    inference_times.append(
        inference_time
    )

    # --------------------------------------------------------
    # Decode
    # --------------------------------------------------------

    prediction = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    predictions.append(
        prediction
    )

    references.append(
        reference_summary
    )

    # --------------------------------------------------------
    # Output word count
    # --------------------------------------------------------

    output_words = len(
        prediction.split()
    )

    output_word_counts.append(
        output_words
    )

    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    print(
        f"Document {index + 1}/{len(test_pairs)} "
        f"| File: {os.path.basename(judgment_path)} "
        f"| Input: {input_words} words "
        f"| Output: {output_words} words "
        f"| Time: {inference_time:.3f}s"
    )

# ============================================================
# ROUGE
# ============================================================

print("\nCalculating ROUGE scores...")

rouge_results = rouge.compute(
    predictions=predictions,
    references=references,
    use_stemmer=True
)

# ============================================================
# LENGTH METRICS
# ============================================================

total_input_words = sum(
    input_word_counts
)

total_output_words = sum(
    output_word_counts
)

average_input_words = (
    total_input_words /
    len(input_word_counts)
)

average_output_words = (
    total_output_words /
    len(output_word_counts)
)

compression_ratio = (
    total_output_words /
    total_input_words
    if total_input_words > 0
    else 0
)

compression_percentage = (
    (1 - compression_ratio) * 100
)

# ============================================================
# INFERENCE METRICS
# ============================================================

total_inference_time = sum(
    inference_times
)

average_inference_time = (
    total_inference_time /
    len(inference_times)
)

# ============================================================
# SAVE RESULTS
# ============================================================

results = {

    # ROUGE
    "rouge1": round(
        rouge_results["rouge1"],
        4
    ),

    "rouge2": round(
        rouge_results["rouge2"],
        4
    ),

    "rougeL": round(
        rouge_results["rougeL"],
        4
    ),

    "rougeLsum": round(
        rouge_results["rougeLsum"],
        4
    ),

    # Dataset
    "num_test_samples": len(test_pairs),

    "dataset": "IN-Abs",

    # Word statistics
    "total_input_words": total_input_words,

    "total_output_words": total_output_words,

    "average_input_words": round(
        average_input_words,
        2
    ),

    "average_output_words": round(
        average_output_words,
        2
    ),

    # Compression
    "compression_ratio": round(
        compression_ratio,
        4
    ),

    "compression_percentage": round(
        compression_percentage,
        2
    ),

    # Inference
    "total_inference_time_seconds": round(
        total_inference_time,
        4
    ),

    "average_inference_time_seconds": round(
        average_inference_time,
        4
    ),

    # Model
    "total_parameters": total_parameters,

    "trainable_parameters": trainable_parameters,

    "model_size_mb": round(
        model_size_mb,
        2
    ),

    "device": str(device),

    "model_path": MODEL_PATH
}

# ============================================================
# WRITE JSON
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )

# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("OVERALL MODEL EVALUATION")
print("=" * 60)

print(
    f"Dataset             : IN-Abs"
)

print(
    f"Test samples        : {len(test_pairs)}"
)

print(
    f"ROUGE-1             : "
    f"{rouge_results['rouge1']:.4f}"
)

print(
    f"ROUGE-2             : "
    f"{rouge_results['rouge2']:.4f}"
)

print(
    f"ROUGE-L             : "
    f"{rouge_results['rougeL']:.4f}"
)

print(
    f"ROUGE-Lsum          : "
    f"{rouge_results['rougeLsum']:.4f}"
)

print(
    f"Average input words : "
    f"{average_input_words:.2f}"
)

print(
    f"Average output words: "
    f"{average_output_words:.2f}"
)

print(
    f"Compression         : "
    f"{compression_percentage:.2f}%"
)

print(
    f"Model parameters    : "
    f"{total_parameters:,}"
)

print(
    f"Model size          : "
    f"{model_size_mb:.2f} MB"
)

print(
    f"Avg inference time  : "
    f"{average_inference_time:.4f} sec"
)

print("\nSaved:", OUTPUT_FILE)