import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core._judge_wrapper_base import _main

if __name__ == "__main__":
    _main("qa_rag_results_deepseek_chat", "qa_rag_eval_deepseek_chat_by_gemini")

