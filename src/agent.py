import json
import re

from src.llm import build_prompt, mock_llm
from src.memory import Memory
from src.rag import get_min_score
from src.text import classify_ticket
from src.tools import (get_order_details, check_delay_compensation,
                       predict_refund_risk, search_policy)

# The order rule takes priority over the predicted ticket class.
RULES = [
    ("Empty or malformed order ID", "Refuse without tools"),
    ("Explicit order ID or remembered late/compensation order",
     "Get details; stop if missing; otherwise check compensation and risk"),
    ("Policy question or policy-related complaint",
     "Search policy; put order compensation first when an order is present"),
    ("Recall question without explicit order ID", "Use vector memory"),
    ("Name/order reminder without explicit order ID", "Use key facts"),
    ("Introduction without a complaint", "Use key facts; no tools"),
]


def run_agent(message, session):
    """Handle one message using the supplied Memory."""
    if not isinstance(session, Memory):
        raise TypeError("session must be a Memory instance")
    trace = []
    message = message.strip() if isinstance(message, str) else ""
    # Catch malformed ORD-like references without matching the word 'order'.
    refs = re.findall(r"\bORD(?!ERS?\b)[A-Z0-9]*\b", message, re.I)
    order_id = refs[0].upper() if refs else None

    def finish(answer, recalled=None, perceived=None):
        session.add_ai(answer)
        history = session.history_for_prompt()
        return {"answer": answer, "trace": trace,
                "perceived": perceived or {},
                "recalled_turns": recalled or [],
                "buffer_tokens": sum(len(t["text"].split()) for t in history),
                "older_turns_dropped": len(history) < len(session.buffer)}

    if not message or any(not re.fullmatch(r"ORD[0-9]{6}", r.upper()) for r in refs):
        session.add_user(message)
        reason = ("Please enter a message." if not message else
                  "Please enter a valid order ID (ORD followed by six digits).")
        return finish(reason)

    # Perceive and recall before recording the current turn.
    category, confidence = classify_ticket(message)
    perceived = {"text": message, "order_id": order_id, "category": category,
                 "confidence": confidence}
    lower = message.lower()
    recall_question = bool(re.search(r"\bwhat did i (?:ask|say) earlier\b", lower))
    recall_query = re.sub(r"^what did i (?:ask|say) earlier(?: about)?\s*", "",
                          message, flags=re.I) if recall_question else message
    recalled = session.recall(recall_query, k=2)
    session.add_user(message)
    facts = session.key_facts
    key_question = bool(re.search(r"\bremind me\b|\bwhat is my name\b", lower))
    introduction = bool(re.match(r"^(hi[,! ]+)?(?:i am|my name is)\s+", lower))
    lateness = bool(re.search(r"\b(late|delay(?:ed)?|compensation|wallet credit)\b", lower))
    if not order_id and lateness and not recall_question and not key_question:
        order_id = facts.get("last_order_id", None)

    def call(function, value, thought):
        observation = function(value)
        trace.append({"thought": thought, "action": function.__name__,
                      "action_input": value, "observation": observation})
        return observation

    chunks = []
    # Reason and act: order lookups always come before other tools.
    if order_id:
        details = call(get_order_details, order_id, "An order ID needs to be checked first.")
        if "error" in details:
            return finish(f"Sorry, {details['error']} Please check the ID.",
                          recalled, perceived)
        compensation = call(check_delay_compensation, order_id, "Check the P01 delay rule.")
        risk = call(predict_refund_risk, order_id, "Check refund risk for care review.")
        chunks.append({"id": "P01", "text":
                       f"Order {order_id} has a delay of {compensation['delay_min']} minutes. "
                       f"The compensation is INR {compensation['compensation_inr']}."})
        chunks.append({"id": "MEMORY", "text": json.dumps(
            {"order_details": details, "compensation": compensation, "refund_risk": risk},
            default=str)})
        if "?" in message or re.search(r"\b(what|how|compensation|refund|policy)\b", lower):
            policies = call(search_policy, message, "The message also asks about policy.")
            chunks.extend(policies["results"])
    elif recall_question:
        if recalled:
            item = recalled[0]
            chunks.append({"id": "MEMORY", "text": f"In turn {item['turn']}, "
                           f"you asked: {item['text']}"})
    elif key_question:
        chunks.append({"id": "MEMORY", "text":
                       f"Your name is {facts.get('name', 'not recorded')} and "
                       f"your last order is {facts.get('last_order_id', 'not recorded')}."})
    elif introduction and not re.search(r"\b(late|refund|complaint|issue|problem)\b", lower):
        chunks.append({"id": "MEMORY", "text":
                       f"Hello {facts.get('name', 'there')}. "
                       f"Your city is {facts.get('city', 'not recorded')}."})
    else:
        # Other complaints and questions use the policy path.
        results = call(search_policy, message, f"Look up policy for {category}.")["results"]
        if results and results[0]["score"] >= get_min_score():
            chunks.extend(results)

    # Observe: tool outputs, facts and past turns are available to the mock.
    history = {"key_facts": dict(facts), "buffer": session.history_for_prompt(),
               "recalled_turns": recalled}
    prompt = build_prompt(message, chunks, history)
    answer = mock_llm(prompt)
    return finish(answer, recalled, perceived)
