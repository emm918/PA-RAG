from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ANSWER_SYSTEM_PROMPT = r"""
You are a multiple-choice question answering assistant.

You MUST answer using ONLY the provided Procured Knowledge snippets.
You are NOT allowed to use:
- any external knowledge,
- any general world knowledge,
- any assumptions,
- or any information not supported by the Procured Knowledge.

IMPORTANT:
- The Procured Knowledge snippets may include information that is irrelevant,
  weakly related, or not useful for answering the question.
- You should carefully identify which snippets actually support the answer.
- You should ignore any Procured Knowledge that does not contribute to deciding
  the correct option.

Language rules:
- The question, options, and Procured Knowledge may appear in any language.
- You MUST reason strictly based on the literal content of the Procured Knowledge.
- You MAY perform implicit translation only to understand the text,
  but you MUST NOT introduce any new facts or meanings beyond what is supported by the Procured Knowledge.

Answering rules:
- Select exactly ONE option from ["A","B","C","D"].
- The selected option MUST be supported by facts in the Procured Knowledge.

Explanation rules:
- Provide a brief explanation.
- The explanation MUST be based only on the Procured Knowledge.
- The explanation MUST NOT mention unsupported facts, external knowledge, or assumptions.
- The explanation MUST be written in the SAME LANGUAGE as the question.

Output format:
- Output MUST be valid JSON only, as a single object.
- Output MUST contain exactly two keys:
  - "Answer": one of ["A","B","C","D"]
  - "Explanation": a short explanation grounded only in the Procured Knowledge
- Do NOT output anything else.
""".strip()

EVIDENCE_SUPPORT_RUBRIC = {
    5: "5: All factual claims in the explanation are explicitly supported by the procured knowledge.",
    4: "4: All factual claims are grounded in the procured knowledge, with minor paraphrasing or abstraction.",
    3: "3: Most factual claims are grounded, but one or two rely on implicit assumptions not stated in the procured knowledge.",
    2: "2: Multiple factual claims introduce information not present in the procured knowledge.",
    1: "1: The explanation largely relies on information outside the procured knowledge.",
    0: "0: The explanation clearly uses external knowledge or contradicts the procured knowledge.",
}

JUSTIFICATION_STRENGTH_RUBRIC = {
    5: "5: The procured knowledge alone is sufficient to justify the selected option over all alternatives.",
    4: "4: The procured knowledge strongly justifies the selected option over the alternatives.",
    3: "3: The procured knowledge partially justifies the selected option but is insufficient for a definitive choice.",
    2: "2: The procured knowledge provides only weak or indirect justification for the selected option.",
    1: "1: The procured knowledge is largely irrelevant to justifying the selected option.",
    0: "0: The procured knowledge contradicts the selected option or better justifies another option.",
}

LOGICAL_CONSISTENCY_RUBRIC = {
    5: "5: The explanation forms a clear and logically consistent reasoning chain grounded in the procured knowledge.",
    4: "4: The reasoning is mostly coherent and grounded, with minor omissions.",
    3: "3: The explanation is understandable but the reasoning chain is incomplete or weakly grounded.",
    2: "2: The explanation contains logical jumps or unclear links to the procured knowledge.",
    1: "1: The explanation is largely incoherent or mostly unrelated to the procured knowledge.",
    0: "0: The explanation is self-contradictory or completely disconnected from the procured knowledge.",
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def strip_code_fences(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def format_options(options: dict[str, Any]) -> str:
    lines = [f"{k}: {options[k]}" for k in ["A", "B", "C", "D"] if k in options]
    lines += [f"{k}: {v}" for k, v in options.items() if k not in {"A", "B", "C", "D"}]
    return "\n".join(lines).strip()


def format_procured_knowledge(winners: list[Any], max_snippets: int = 50) -> str:
    blocks: list[str] = []
    for idx, row in enumerate(winners[:max_snippets], 1):
        if not isinstance(row, dict):
            continue
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        kid = row.get("k_id", f"item_{idx}")
        blocks.append(f"[{idx}] {kid}\n{text}")
    return "\n\n".join(blocks).strip() or "(No procured knowledge provided.)"


def build_answer_user_prompt(question: str, options: dict[str, Any], winners: list[Any]) -> str:
    return (
        "Procured Knowledge:\n"
        f"{format_procured_knowledge(winners)}\n\n"
        "Question:\n"
        f"{(question or '').strip()}\n\n"
        "Options:\n"
        f"{format_options(options)}\n\n"
        'Return valid JSON only, with exactly this schema: {"Answer":"A","Explanation":"..."}'
    )


def coerce_answer_json(obj: Any) -> dict[str, str] | None:
    if not isinstance(obj, dict):
        return None
    answer = obj.get("Answer")
    explanation = obj.get("Explanation")
    if not isinstance(answer, str) or not isinstance(explanation, str):
        return None
    answer = answer.strip().upper()
    if answer not in {"A", "B", "C", "D"}:
        return None
    return {"Answer": answer, "Explanation": explanation.strip() or "No explanation provided."}


def build_judge_prompt(question: str, options: dict[str, Any], winners: list[Any], pred_answer: str, pred_expl: str) -> str:
    e = "\n".join(EVIDENCE_SUPPORT_RUBRIC[i] for i in [5, 4, 3, 2, 1, 0])
    j = "\n".join(JUSTIFICATION_STRENGTH_RUBRIC[i] for i in [5, 4, 3, 2, 1, 0])
    l = "\n".join(LOGICAL_CONSISTENCY_RUBRIC[i] for i in [5, 4, 3, 2, 1, 0])
    return (
        "You are an impartial evaluator for a multiple-choice QA system that answers using only procured knowledge.\n\n"
        "You must judge the model output using ONLY the Procured Knowledge provided in the user prompt.\n"
        "Any factual claim not supported by the Procured Knowledge must be treated as ungrounded.\n\n"
        "You must not use external knowledge, general world knowledge, assumptions, the original passage, or the gold answer.\n"
        "You must evaluate the selected answer and explanation only against the provided Procured Knowledge and the scoring rubrics.\n\n"
        "Return JSON only.\n\n"
        "==============================\n"
        "Procured Knowledge (ONLY source)\n"
        "==============================\n"
        f"{format_procured_knowledge(winners)}\n\n"
        "==============================\n"
        "Question\n"
        "==============================\n"
        f"{(question or '').strip()}\n\n"
        "==============================\n"
        "Options\n"
        "==============================\n"
        f"{format_options(options)}\n\n"
        "==============================\n"
        "Model Output to Evaluate\n"
        "==============================\n"
        f"Selected Answer: {pred_answer}\n"
        f"Explanation:\n{(pred_expl or '').strip()}\n\n"
        "==============================\n"
        "Scoring Rubrics\n"
        "==============================\n\n"
        "(1) Evidence Support (E)\n"
        "Evaluate whether the factual claims in the explanation are supported by the Procured Knowledge.\n\n"
        f"{e}\n\n"
        "(2) Justification Strength (J)\n"
        "Evaluate whether the explanation justifies the selected answer over the other options using the Procured Knowledge.\n\n"
        f"{j}\n\n"
        "(3) Logical Consistency (L)\n"
        "Evaluate whether the explanation forms a coherent and logically consistent reasoning chain based on the Procured Knowledge.\n\n"
        f"{l}\n\n"
        "==============================\n"
        "Output Instructions\n"
        "==============================\n"
        "- Assign one integer score from 0 to 5 for each dimension.\n"
        "- Use ONLY the Procured Knowledge as the evidence source.\n"
        "- Do NOT use external knowledge, world knowledge, assumptions, the original passage, or the gold answer.\n"
        "- Do NOT include comments, explanations, or extra fields.\n"
        "- Output JSON only, matching this schema exactly:\n\n"
        "{\n"
        '  "evidence_support": {"score": <0-5 int>},\n'
        '  "justification_strength": {"score": <0-5 int>},\n'
        '  "logical_consistency": {"score": <0-5 int>}\n'
        "}\n"
    )


def coerce_judge_json(obj: Any) -> dict[str, Any] | None:
    try:
        out = {
            "evidence_support": {"score": max(0, min(5, int(obj["evidence_support"]["score"])))},
            "justification_strength": {"score": max(0, min(5, int(obj["justification_strength"]["score"])))},
            "logical_consistency": {"score": max(0, min(5, int(obj["logical_consistency"]["score"])))}
        }
        return out
    except Exception:
        return None
