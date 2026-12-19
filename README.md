# Legal Document Summarizer (Phi-4-mini-instruct)

An AI-based legal document summarization system powered by `microsoft/Phi-4-mini-instruct` causal language model with an evidence-selection fusion architecture.

## Core Architecture

1. **Document Evidence Selection**:
   Selects paragraph and section units from across the entire legal document (Beginning, Background, Middle, Arguments, Evidence, Reasoning, Findings, and Mandatory Final Decision).

2. **Evidence Packs**:
   - `BRIEF_EVIDENCE ⊆ DETAILED_EVIDENCE`
   - Brief evidence covers core facts, dispute, main issue, and final outcome.
   - Detailed evidence contains substantially more information covering procedural history, party arguments, legal reasoning, findings, and court directions.

3. **Causal Neural Fusion**:
   `microsoft/Phi-4-mini-instruct` generates the final summaries directly using instruction-following causal language model inference.

```text
Full Legal Document
        │
        ▼
Paragraph & Section Evidence Pipeline
        │
        ├─────────────────────────┐
        ▼                         ▼
  Brief Evidence          Detailed Evidence
        │                         │
        ▼                         ▼
Phi-4-mini-instruct       Phi-4-mini-instruct
        │                         │
        ▼                         ▼
  Brief Summary           Detailed Summary
```

## Hardware & Quantization Support

- **Automatic Device Detection**: CUDA GPU or CPU.
- **4-Bit Quantization**: Uses `bitsandbytes` NF4 quantization when running on NVIDIA GPU with 4GB VRAM.
- **CPU Fallback**: Uses `torch.float32` precision when CUDA GPU is unavailable.

## Model

- **Model ID**: `microsoft/Phi-4-mini-instruct`
- **Type**: Causal Language Model (`AutoModelForCausalLM`)

## How to Run

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Standalone Test
```bash
python test_phi4_standalone.py
```

### Run Gradio Application
```bash
python app.py
```

### Test Multi-Document Types
```bash
python test_generic_docs.py
```

### Run Evaluation Script
```bash
python evaluate_model.py --max_test_samples 5 --mode both
```