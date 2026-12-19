import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

JUDGMENT_FILE = r"D:\Mini project\h\legDoc\dataset\IN-Abs\test-data\judgement\4807.txt"
SUMMARY_FILE  = r"D:\Mini project\h\legDoc\dataset\IN-Abs\test-data\summary\4807.txt"

# 1. Read Original Judgment & Reference Summary
with open(JUDGMENT_FILE, "r", encoding="utf-8", errors="ignore") as f:
    orig_judgment = f.read().strip()

with open(SUMMARY_FILE, "r", encoding="utf-8", errors="ignore") as f:
    ref_summary = f.read().strip()

print("=" * 70)
print("DIAGNOSTIC TEST -- NO PIPELINE / NO PROMPT ENGINEERING / NO PRE/POST-PROCESSING")
print("=" * 70)
print(f"Test File: 4807.txt")
print(f"Original Judgment character count : {len(orig_judgment)}")
print(f"Reference Summary character count  : {len(ref_summary)}")

# -------------------------------------------------------------
# TEST 1: FINE-TUNED MODEL (./fine_tuned_legal_model)
# -------------------------------------------------------------
print("\n" + "-" * 70)
print("1. LOADING FINE-TUNED MODEL: ./fine_tuned_legal_model")
print("-" * 70)

ft_dir = "./fine_tuned_legal_model"
ft_tokenizer = AutoTokenizer.from_pretrained(ft_dir)
ft_model = AutoModelForSeq2SeqLM.from_pretrained(ft_dir).to(DEVICE)
ft_model.eval()

# Tokenize raw judgment directly (max 384 tokens as used during training)
# Training prompt format was: "summarize legal judgment: " + text
ft_inputs = ft_tokenizer(
    "summarize legal judgment: " + orig_judgment,
    return_tensors="pt",
    truncation=True,
    max_length=384
).to(DEVICE)

with torch.no_grad():
    ft_output_ids = ft_model.generate(
        **ft_inputs,
        max_new_tokens=150,
        num_beams=3,
        do_sample=False
    )

ft_model_summary = ft_tokenizer.decode(ft_output_ids[0], skip_special_tokens=True)

# -------------------------------------------------------------
# TEST 2: BASE MODEL (sshleifer/distilbart-cnn-12-6)
# -------------------------------------------------------------
print("\n" + "-" * 70)
print("2. LOADING BASE MODEL: sshleifer/distilbart-cnn-12-6")
print("-" * 70)

base_name = "sshleifer/distilbart-cnn-12-6"
base_tokenizer = AutoTokenizer.from_pretrained(base_name)
base_model = AutoModelForSeq2SeqLM.from_pretrained(base_name).to(DEVICE)
base_model.eval()

base_inputs = base_tokenizer(
    orig_judgment,
    return_tensors="pt",
    truncation=True,
    max_length=384
).to(DEVICE)

with torch.no_grad():
    base_output_ids = base_model.generate(
        **base_inputs,
        max_new_tokens=150,
        num_beams=3,
        do_sample=False
    )

base_model_summary = base_tokenizer.decode(base_output_ids[0], skip_special_tokens=True)

# -------------------------------------------------------------
# PRINT RESULTS & COMPARISON
# -------------------------------------------------------------
print("\n" + "=" * 70)
print("ORIGINAL JUDGMENT (FIRST 600 CHARS):")
print("=" * 70)
print(orig_judgment[:600] + "...\n")

print("=" * 70)
print("REFERENCE SUMMARY (GROUND TRUTH):")
print("=" * 70)
print(ref_summary + "\n")

print("=" * 70)
print("FINE-TUNED MODEL SUMMARY (./fine_tuned_legal_model):")
print("=" * 70)
print(ft_model_summary + "\n")

print("=" * 70)
print("BASE MODEL SUMMARY (sshleifer/distilbart-cnn-12-6):")
print("=" * 70)
print(base_model_summary + "\n")
print("=" * 70)
