from pathlib import Path

import pandas as pd

from src.agent import RULES, run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory

ROOT = Path(__file__).resolve().parents[1]
MESSAGES = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", 104, 100),
    ("Order ORD000047 arrived late", 58, 50),
    ("ORD000009 reached after a long wait", 30, 50),
    ("ORD000001 was a bit late", 29, 0),
    ("ORD000002 was fine, just checking the status", 8, 0),
    ("ORD999999 never reached me", None, None),
    ("Where is ORD00026?", None, None),
    ("How long does a card refund take?", None, None),
]


def actions(result):
    return [entry["action"] for entry in result["trace"]]


def main():
    session = Memory()
    transcript, outcomes = [], []
    for turn, message in enumerate(MESSAGES, 1):
        result = run_agent(message, session)
        recalled = "; ".join(f"Turn {t['turn']} ({t['score']:.4f}): {t['text']}"
                             for t in result["recalled_turns"])
        transcript.append({"Turn": turn, "User": message, "Answer": result["answer"],
                           "Tools": ", ".join(actions(result)) or "None",
                           "Buffer tokens": result["buffer_tokens"],
                           "Older turns dropped": result["older_turns_dropped"],
                           "Recalled turns": recalled or "None"})
        outcomes.append(result)
    checks = [
        all(r["buffer_tokens"] <= MAX_CONTEXT_TOKENS for r in outcomes),
        len(session.buffer) == 24 and len(session.vector_memory) == 12,
        all(v in outcomes[2]["answer"] for v in ["ORD000266", "104", "INR 100", "[P01]"]),
        outcomes[10]["older_turns_dropped"],
        all(v in outcomes[10]["answer"] for v in ["ORD000266", "Aarav", "[MEMORY]"]),
        all(v.lower() in outcomes[11]["answer"].lower()
            for v in ["turn 6", "registered mobile number", "[MEMORY]"]),
        any(r["turn"] == 6 for r in outcomes[11]["recalled_turns"]),
    ]
    memory_notes = ("Turn 3 uses the last order ID from key facts. Turn 11 uses key facts "
                    "after old buffer entries are omitted. Turn 12 uses vector recall; "
                    "the recalled turn and cosine score are shown in the transcript.")

    rows = []
    for i, (message, delay, amount) in enumerate(SCENARIOS, 1):
        result = run_agent(message, Memory())
        called = actions(result)
        comp = next((x["observation"] for x in result["trace"]
                     if x["action"] == "check_delay_compensation"), {})
        if i <= 5:
            passed = (comp.get("delay_min") == delay and comp.get("compensation_inr") == amount
                      and comp.get("policy_id") == "P01"
                      and "[P01]" in result["answer"]
                      and called[:2] == ["get_order_details", "check_delay_compensation"])
            expected = f"Delay {delay}, INR {amount}, P01"
        elif i == 6:
            expected = "Only get_order_details; not found"
            passed = (called == ["get_order_details"] and "error" in result["trace"][0]["observation"]
                      and "not found" in result["answer"].lower())
        elif i == 7:
            expected = "Malformed ID; no tools"
            passed = not called and "valid order ID" in result["answer"]
        else:
            expected = "search_policy, P02"
            passed = called == ["search_policy"] and result["answer"].endswith("[P02]")
        checks.append(passed)
        rows.append({"Scenario": i, "Message": message, "Expected": expected,
                     "Tools": ", ".join(called) or "None", "Delay": comp.get("delay_min", ""),
                     "INR": comp.get("compensation_inr", ""), "Answer": result["answer"],
                     "Pass": passed})
    invalid = run_agent("   ", Memory())
    checks.append(not invalid["trace"] and invalid["answer"] == "Please enter a message.")
    checks.append(all(set(entry) == {"thought", "action", "action_input", "observation"}
                      for result in outcomes for entry in result["trace"]))
    text = "# Care agent report\n\n## Rule table\n\n"
    text += pd.DataFrame(RULES, columns=["Condition", "Action"]).to_markdown(index=False)
    text += "\n\n## 12-turn conversation\n\n" + pd.DataFrame(transcript).to_markdown(index=False)
    text += "\n\n" + memory_notes + "\n\n## Scenario evaluation\n\n"
    text += pd.DataFrame(rows).to_markdown(index=False)
    text += ("\n\n## Invalid input\n\nScenarios 6 and 7 cover unknown and malformed IDs. "
             f"Whitespace-only input: {invalid['answer']} Tools called: {actions(invalid)}.\n\n"
             "## Single agent or several\n\n"
             "- One agent is enough for four local tools and a short conversation.\n"
             "- A rule table makes decisions and validation easy to inspect.\n"
             "- Shared memory avoids passing customer facts between agents.\n"
             "- I would split agents if policy, order handling and risk became separate services.\n"
             "- An order agent would validate IDs and return delivery facts.\n"
             "- A policy agent would return policy sections with source IDs.\n"
             "- A risk agent would return a probability and flag; the care agent would combine "
             "those results and the session facts for a human-reviewed response.\n")
    (ROOT / "docs/agent_report.md").write_text(text, encoding="utf-8")
    print(text)
    assert all(checks), f"Agent checks failed: {[i for i,v in enumerate(checks, 1) if not v]}"
    print("Part E checks passed.")


if __name__ == "__main__":
    main()
