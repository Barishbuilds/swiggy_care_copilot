import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from src.text import embed_texts

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data/processed/policy_store.json"
SETTINGS = ROOT / "data/processed/rag_settings.json"
MIN_SCORE = json.loads(SETTINGS.read_text(encoding="utf-8"))["min_score"] if SETTINGS.exists() else None

QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01", "wait versus late delivery"),
    ("How long until the money is back in my bank account after cancelling?", "P02", "money back versus approved refunds"),
    ("They forgot to include my raita", "P03", "forgot raita versus missing item"),
    ("The biryani was stone cold and soggy when it arrived", "P04", "biryani versus food quality"),
    ("Amount debited from my UPI but the order did not go through", "P05", "debited versus deducted"),
    ("Can I pay by cash for a 3000 rupee order?", "P06", "pay by cash versus Cash on Delivery"),
    ("I changed my mind right after placing the order, any charge?", "P07", "changed my mind versus cancellation"),
    ("Can I use two coupons together?", "P08", "coupons versus promo codes"),
    ("I got a new SIM and need to update my registered number", "P09", "new SIM versus mobile number"),
    ("The app freezes whenever I open the cart", "P10", "freezes versus freezing"),
    ("Do Gold members pay delivery fee on small orders?", "P11", "delivery fee versus free delivery"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12", "unsolved issue versus escalation"),
]
OUTSIDE = ["What is the capital of Australia?",
           "Recommend a good laptop under 60000 rupees",
           "How do I invest in mutual funds?"]


def section_chunks(text):
    matches = list(re.finditer(r"(?m)^## (P\d{2}) - .+$", text))
    chunks = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunks.append({"id": match.group(1), "text": text[match.start():end],
                       "policy_ids": [match.group(1)], "start": match.start(), "end": end})
    return chunks


def fixed_chunks(text, size=200):
    sections = section_chunks(text)
    chunks = []
    for start in range(0, len(text), size):
        end = min(start + size, len(text))
        overlap = [c["id"] for c in sections if start < c["end"] and end > c["start"]]
        chunks.append({"id": f"F{len(chunks)+1:02d}", "text": text[start:end],
                       "policy_ids": overlap, "start": start, "end": end})
    return chunks


def cosine_sim(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def build_store(chunks):
    vectors = embed_texts([c["text"] for c in chunks])
    assert vectors.shape == (len(chunks), 384)
    return [dict(c, vector=v.tolist()) for c, v in zip(chunks, vectors)]


@lru_cache(maxsize=1)
def load_store():
    return json.loads(STORE.read_text(encoding="utf-8"))


def rank(vector, store, k):
    scored = [{**{key: c[key] for key in ("id", "text", "policy_ids")},
               "score": cosine_sim(vector, c["vector"])} for c in store]
    return sorted(scored, key=lambda c: (-c["score"], c["id"]))[:k]


def retrieve(query, k=3, store=None):
    store = load_store() if store is None else store
    return rank(embed_texts([query])[0], store, k)


def keywords(text):
    return set(re.findall(r"[a-z]+", text.lower())) - ENGLISH_STOP_WORDS


def keyword_retrieve(query, k=3, store=None):
    store = load_store() if store is None else store
    words = keywords(query)
    rows = [dict(id=c["id"], text=c["text"], policy_ids=c["policy_ids"],
                 score=len(words & keywords(c["text"]))) for c in store]
    return sorted(rows, key=lambda c: (-c["score"], c["id"]))[:k]


def get_min_score():
    if MIN_SCORE is None:
        raise RuntimeError("Run python -m src.rag to calibrate MIN_SCORE.")
    return MIN_SCORE


def main():
    global MIN_SCORE
    from src.llm import answer, build_prompt, mock_llm, REFUSAL

    text = (ROOT / "data/raw/policies.md").read_text(encoding="utf-8")
    sections = section_chunks(text)
    fixed = fixed_chunks(text)
    assert [c["id"] for c in sections] == [f"P{i:02d}" for i in range(1, 13)]
    assert "".join(c["text"] for c in fixed) == text
    report = ["# Policy retrieval and grounded answers"]

    def add(title, body):
        section = f"## {title}\n\n{body}"
        print(section, flush=True)
        report.append(section)

    # Show real cuts through words, not hand-written examples.
    examples = []
    for c in fixed:
        a, b = c["start"], c["end"]
        cuts = ((a > 0 and text[a-1].isalnum() and text[a].isalnum()) or
                (b < len(text) and text[b-1].isalnum() and text[b].isalnum()))
        if cuts:
            examples.append(c)
        if len(examples) == 3:
            break
    assert len(examples) == 3
    add("Chunking", f"Section chunks: {len(sections)}. Fixed chunks: {len(fixed)} "
        f"(200 characters, last may be shorter).\n\n"
        + "\n\n".join(f"{c['id']}:\n\n```text\n{c['text']}\n```" for c in examples)
        + "\n\nThe cuts split words or clauses and can separate a rule from its "
        "conditions. Sections retain the policy ID and complete meaning.")

    section_store, fixed_store = build_store(sections), build_store(fixed)
    STORE.parent.mkdir(exist_ok=True)
    STORE.write_text(json.dumps(section_store, ensure_ascii=False), encoding="utf-8")
    load_store.cache_clear()
    differences = []
    for a in section_store:
        for b in fixed_store:
            ours = cosine_sim(a["vector"], b["vector"])
            reference = cosine_similarity([a["vector"]], [b["vector"]])[0, 0]
            differences.append(abs(ours - reference))
    assert len(differences) >= 20 and max(differences) <= 1e-6
    add("Embeddings and cosine similarity",
        f"Section matrix: ({len(sections)}, 384); fixed matrix: ({len(fixed)}, 384). "
        f"Compared {len(differences)} vector pairs. Maximum absolute difference: "
        f"{max(differences):.12g}. Section store saved to data/processed/policy_store.json.")

    results, notes = [], []
    totals = {name: [0, 0] for name in ["Section semantic", "Fixed semantic", "Keyword"]}
    for question, correct, gap in QUESTIONS:
        qv = embed_texts([question])[0]
        ranked = {"Section semantic": rank(qv, section_store, 3),
                  "Fixed semantic": rank(qv, fixed_store, 3),
                  "Keyword": keyword_retrieve(question, store=section_store)}
        row = {"Question": question, "Correct": correct}
        for name, hits in ranked.items():
            top1 = correct in hits[0]["policy_ids"]
            top3 = any(correct in c["policy_ids"] for c in hits)
            totals[name][0] += int(top1)
            totals[name][1] += int(top3)
            row[name + " top 1"] = hits[0]["id"] + (
                " (" + ", ".join(hits[0]["policy_ids"]) + ")" if name == "Fixed semantic" else "")
            row[name + " hit@1"] = top1
            row[name + " hit@3"] = top3
            if name != "Keyword" and not top1:
                reason = ("The 200-character cut may separate relevant wording from the full rule."
                          if name == "Fixed semantic" else
                          "Likely competing policy vocabulary or indirect wording: " + gap + ".")
                notes.append(f"- {correct}, {name} top-1 miss: {reason}")
            if name != "Keyword" and not top3:
                notes.append(f"- {correct}, {name} top-3 miss: relevant wording did not rank highly.")
        if ((not row["Keyword hit@1"] and (row["Section semantic hit@1"] or row["Fixed semantic hit@1"]))
            or (not row["Keyword hit@3"] and (row["Section semantic hit@3"] or row["Fixed semantic hit@3"]))):
            notes.append(f"- {correct}, keyword miss recovered by semantics: {gap}.")
        results.append(row)
    summary = pd.DataFrame([{"Method": n, "hit@1 count": f"{a}/12",
                              "hit@1 (%)": a/12*100, "hit@3 count": f"{b}/12",
                              "hit@3 (%)": b/12*100} for n, (a,b) in totals.items()])
    add("Retrieval evaluation", summary.to_markdown(index=False, floatfmt=".2f")
        + "\n\n" + pd.DataFrame(results).to_markdown(index=False)
        + "\n\n" + ("\n".join(notes) or "No retrieval misses."))

    # Calibrate one cutoff using the required out-of-scope questions.
    scores_in = [retrieve(q)[0]["score"] for q, _, _ in QUESTIONS]
    scores_out = [retrieve(q)[0]["score"] for q in OUTSIDE]
    MIN_SCORE = math.ceil((max(scores_out) + 0.001) * 1000) / 1000
    SETTINGS.write_text(json.dumps({"min_score": MIN_SCORE}, indent=2), encoding="utf-8")
    rows, correct_count, refused_in, refused_out = [], 0, 0, 0
    for (q, correct), score in zip(
        [(q, p) for q, p, _ in QUESTIONS] + [(q, None) for q in OUTSIDE],
        scores_in + scores_out
    ):
        response = answer(q)
        refused = response == REFUSAL
        success = response.endswith(f"[{correct}]") if correct else refused
        if correct:
            correct_count += int(success)
            refused_in += int(refused)
        else:
            refused_out += int(refused)
        rows.append({"Question": q, "Expected": correct or "Refuse",
                     "Top-1 cosine": score, "Answer": response, "Correct": success})
    add("Hallucination check",
        f"MIN_SCORE = {MIN_SCORE:.3f}. Highest out-of-scope score: {max(scores_out):.6f}; "
        f"lowest in-scope score: {min(scores_in):.6f}. The cutoff is just above "
        "the largest out-of-scope score, rounded upward. This is calibration "
        "on these examples, not independent evidence of generalization.\n\n"
        + pd.DataFrame(rows).to_markdown(index=False, floatfmt=".6f")
        + f"\n\nCorrect policy IDs: {correct_count}/12. In-scope refusals: "
        f"{refused_in}/12. Correct out-of-scope refusals: {refused_out}/3.")

    add("RAG versus fine-tuning",
        "- Care policy rules change over time.\n"
        "- Delay thresholds and compensation values can be updated in the handbook.\n"
        "- Retrieval can rebuild the index without training a new language model.\n"
        "- Source IDs make an answer easier to check against the current text.\n"
        "- A mock LLM copies policy content instead of guessing missing rules.\n"
        "- Low similarity can trigger refusal, although it cannot guarantee relevance.\n"
        "- Ticket routing is better handled by a trained classifier because it learns "
        "category patterns across labelled examples rather than looking up a policy.")

    prompt = build_prompt(QUESTIONS[0][0], retrieve(QUESTIONS[0][0]), [])
    assert all(f"{label}:" in prompt for label in ["Goal", "Context", "Constraint", "Format", "Example"])
    assert mock_llm(prompt) == mock_llm(prompt)
    assert mock_llm(build_prompt("test", [{"id": "MEMORY", "text": "Name is Aarav."}], [])) == "Name is Aarav. [MEMORY]"
    hits = retrieve(QUESTIONS[0][0])
    assert all(a["score"] >= b["score"] for a, b in zip(hits, hits[1:]))
    (ROOT / "docs/rag_report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    assert refused_out == 3
    print("Part D checks passed.")


if __name__ == "__main__":
    main()
