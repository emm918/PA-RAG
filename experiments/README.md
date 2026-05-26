# PA-RAG Experiments Guide

This folder contains three aligned datasets:

- `cmrc2018`
- `multirc`
- `pubmed`

Each dataset uses the same folder layout and script pipeline.

## 1) Folder Layout (per dataset)

Example: `experiments/pubmed/`

- `raw/`  
  Raw input JSON (must contain exactly **one** `.json` file for `stage1`).
- `staging_data/knowledge/`, `staging_data/queries/`  
  Per-passage intermediate outputs from `stage1`.
- `market_inputs/`  
  Merged artifacts used by procurement/answering:
  - `knowledge.json`
  - `queries.json`
  - `queries_only.json`
  - `queries_embeddings.json`
  - `knowledge_embeddings.json`
  - `knowledge_low_v.json`
  - `knowledge_high_v.json`
  - `kid_holder_mapping.json`
- `qa_rag_procured_items/`, `pa_rag_procured_items/`, `bs_rag_procured_items/`  
  Procurement outputs (subfolders named like `var0.25_b20`).
- `qa_rag_results_*`, `pa_rag_results_*`, `bs_rag_results_*`  
  Answer-generation outputs.
- `qa_rag_eval_*`, `pa_rag_eval_*`, `bs_rag_eval_*`  
  Gemini judge outputs.
- `scripts/`  
  Execution entrypoints + layered implementation (`core/`, `pipeline/`, `runners/`).

## 2) Naming Rules

- Variance/Budget subfolder format:
  - `var0.25_b10`, `var0.25_b20`, `var0.25_b30`
  - `var4.0_b10`, `var4.0_b20`, `var4.0_b30`
- Threshold is fixed to `0.4` in procurement logic.
- QA / PA / BS are fully separated by top-level output directories.

## 3) Environment

- Python 3.10+ recommended
- Install:
  - `openai`
  - `google-genai`
  - `requests`
  - `numpy`

Required env vars:

- `OPENAI_API_KEY` (for `stage1` with `gpt-5-nano` and GPT answering runs)
- `DEEPSEEK_API_KEY` (for DeepSeek answering runs)
- `GOOGLE_CLOUD_PROJECT` (for Vertex Gemini judge)
- Optional: `GOOGLE_CLOUD_LOCATION` (default `us-central1`)

For embeddings (`stage4`, `stage5`), Ollama is used by default:

- default model: `dengcao/Qwen3-Embedding-0.6B:Q8_0`
- default URL: `http://localhost:11434`

## 4) Standard Pipeline (per dataset)

Replace `{DATASET}` with `pubmed`, `cmrc2018`, or `multirc`.

1. Generate per-passage intermediate files:

```bash
python experiments/{DATASET}/scripts/stage1_generate_knowledge_queries.py
```

2. Merge to dataset-level inputs:

```bash
python experiments/{DATASET}/scripts/stage2_merge_knowledge_queries.py
python experiments/{DATASET}/scripts/stage3_export_queries_only.py
```

3. Build embeddings and bids:

```bash
python experiments/{DATASET}/scripts/stage4_embed_queries.py
python experiments/{DATASET}/scripts/stage5_embed_knowledge.py
python experiments/{DATASET}/scripts/stage5_sample_holder_bids.py
python experiments/{DATASET}/scripts/stage6_make_holder_mapping.py
```

4. Run procurement (separate):

```bash
python experiments/{DATASET}/scripts/qa_rag_procurement.py --overwrite
python experiments/{DATASET}/scripts/pa_rag_procurement.py --overwrite
python experiments/{DATASET}/scripts/bs_rag_procurement.py --overwrite
```

5. Generate answers (choose model):

```bash
python experiments/{DATASET}/scripts/run_qa_rag_gpt.py
python experiments/{DATASET}/scripts/run_pa_rag_gpt.py
python experiments/{DATASET}/scripts/run_bs_rag_gpt.py
```

or

```bash
python experiments/{DATASET}/scripts/run_qa_rag_deepseek.py
python experiments/{DATASET}/scripts/run_pa_rag_deepseek.py
python experiments/{DATASET}/scripts/run_bs_rag_deepseek.py
```

6. Judge with Gemini (Vertex):

```bash
python experiments/{DATASET}/scripts/judge_qa_rag_gpt_with_gemini.py
python experiments/{DATASET}/scripts/judge_pa_rag_gpt_with_gemini.py
python experiments/{DATASET}/scripts/judge_bs_rag_gpt_with_gemini.py
```

or deepseek-result variants:

```bash
python experiments/{DATASET}/scripts/judge_qa_rag_deepseek_with_gemini.py
python experiments/{DATASET}/scripts/judge_pa_rag_deepseek_with_gemini.py
python experiments/{DATASET}/scripts/judge_bs_rag_deepseek_with_gemini.py
```

## 5) Common Failure Causes

- `stage1` outputs empty:
  - `OPENAI_API_KEY` missing/invalid
  - `raw/` has 0 or multiple JSON files
- embedding scripts fail:
  - Ollama not running
  - embedding model not pulled
- judge fails:
  - `GOOGLE_CLOUD_PROJECT` not set
  - Vertex permissions unavailable
