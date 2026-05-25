from __future__ import annotations

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR.parents[1]

MARKET_INPUTS_DIR = DATASET_DIR / "market_inputs"
STAGING_DIR = DATASET_DIR / "staging_data"

PA_RAG_PROCURED_DIR = DATASET_DIR / "pa_rag_procured_items"
BS_RAG_PROCURED_DIR = DATASET_DIR / "bs_rag_procured_items"
QA_RAG_PROCURED_DIR = DATASET_DIR / "qa_rag_procured_items"

PA_RAG_RESULTS_GPT_DIR = DATASET_DIR / "pa_rag_results_gpt5_nano"
PA_RAG_RESULTS_DEEPSEEK_DIR = DATASET_DIR / "pa_rag_results_deepseek_chat"
BS_RAG_RESULTS_GPT_DIR = DATASET_DIR / "bs_rag_results_gpt5_nano"
BS_RAG_RESULTS_DEEPSEEK_DIR = DATASET_DIR / "bs_rag_results_deepseek_chat"
QA_RAG_RESULTS_GPT_DIR = DATASET_DIR / "qa_rag_results_gpt5_nano"
QA_RAG_RESULTS_DEEPSEEK_DIR = DATASET_DIR / "qa_rag_results_deepseek_chat"

PA_RAG_EVAL_GPT_DIR = DATASET_DIR / "pa_rag_eval_gpt5_nano_by_gemini"
PA_RAG_EVAL_DEEPSEEK_DIR = DATASET_DIR / "pa_rag_eval_deepseek_chat_by_gemini"
BS_RAG_EVAL_GPT_DIR = DATASET_DIR / "bs_rag_eval_gpt5_nano_by_gemini"
BS_RAG_EVAL_DEEPSEEK_DIR = DATASET_DIR / "bs_rag_eval_deepseek_chat_by_gemini"
QA_RAG_EVAL_GPT_DIR = DATASET_DIR / "qa_rag_eval_gpt5_nano_by_gemini"
QA_RAG_EVAL_DEEPSEEK_DIR = DATASET_DIR / "qa_rag_eval_deepseek_chat_by_gemini"


def canonical_setting_name(name: str) -> str:
    return (
        name.replace("V_random", "QA-RAG")
        .replace("V_sim_relu", "PA-RAG")
        .replace("pay_as_bid", "BS-RAG")
    )
