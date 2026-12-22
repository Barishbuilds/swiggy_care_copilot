import re

from src.rag import cosine_sim
from src.text import embed_texts

MAX_CONTEXT_TOKENS = 150


class Memory:
    def __init__(self):
        self.buffer = []
        self.key_facts = {}
        self.vector_memory = []

    def add_user(self, text):
        self.buffer.append({"role": "user", "text": text})
        # Keep facts separate from the rolling prompt view.
        name = re.search(r"\b(?:I am|My name is)\s+([A-Z][a-z]+)\b", text)
        city = re.search(r"\bfrom\s+([A-Z][a-z]+)\b", text)
        order = re.search(r"\bORD[0-9]{6}\b", text, re.I)
        if name:
            self.key_facts["name"] = name.group(1)
        if city:
            self.key_facts["city"] = city.group(1)
        if order:
            self.key_facts["last_order_id"] = order.group().upper()
        self.vector_memory.append({
            "turn": len(self.vector_memory) + 1,
            "text": text,
            "vector": embed_texts([text])[0].tolist(),
        })

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text})

    def recall(self, query, k=2):
        if not self.vector_memory:
            return []
        vector = embed_texts([query])[0]
        ranked = [{"turn": item["turn"], "text": item["text"],
                   "score": cosine_sim(vector, item["vector"])}
                  for item in self.vector_memory]
        return sorted(ranked, key=lambda item: -item["score"])[:k]

    def history_for_prompt(self):
        # Stop at the first turn that would exceed the budget.
        recent, count = [], 0
        for item in reversed(self.buffer):
            words = len(item["text"].split())
            if count + words > MAX_CONTEXT_TOKENS:
                break
            recent.append(item.copy())
            count += words
        return list(reversed(recent))
