import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = "No policy found for this question."


def build_prompt(query, chunks, history):
    static = (ROOT / "prompts/system_prompt.md").read_text(encoding="utf-8")
    goal, rest = static.split("\nConstraint:", 1)
    lines = []
    for chunk in chunks or []:
        tag = chunk.get("id", chunk.get("chunk_id", chunk.get("source", "")))
        tag = str(tag).strip("[]")
        if not re.fullmatch(r"P\d{2}|MEMORY", tag):
            raise ValueError(f"Invalid context source: {tag}")
        body = " ".join(str(chunk["text"]).split())
        lines.append(f"[{tag}] {body}")
    context = "\n".join(lines) if lines else "INSUFFICIENT"
    return (goal.strip() + "\nQuestion: " + json.dumps(query, ensure_ascii=False)
            + "\nHistory: " + json.dumps(history, ensure_ascii=False, default=str)
            + "\n\nContext:\n" + context + "\n\nConstraint:" + rest)


def mock_llm(prompt):
    # Only the first source in the real Context section is used.
    match = re.search(r"(?m)^Context:\n(.*?)\n\nConstraint:", prompt, re.S)
    if not match or match.group(1).strip() == "INSUFFICIENT":
        return REFUSAL
    first = match.group(1).splitlines()[0]
    source = re.fullmatch(r"\[(P\d{2}|MEMORY)\]\s*(.*)", first)
    if not source or not source.group(2):
        return REFUSAL
    tag, text = source.groups()
    # Drop the policy heading before copying the policy body.
    if tag.startswith("P"):
        text = re.sub(r"^##\s+" + tag + r"\s*-\s*", "", text)
    words = text.split()
    return " ".join(words[:78]) + f" [{tag}]"


def answer(query):
    from src.rag import retrieve, get_min_score

    chunks = retrieve(query, k=3)
    if not chunks or chunks[0]["score"] < get_min_score():
        chunks = []
    return mock_llm(build_prompt(query, chunks, []))
