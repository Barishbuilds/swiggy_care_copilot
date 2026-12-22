import math
import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SEED = 42


def clean_text(s):
    # Remove noisy references before stripping punctuation and digits.
    s = s.lower()
    s = re.sub(r"https?://\S+|www\.\S+", "", s)
    s = re.sub(r"(?:\border\s*)?#?\bord\d+\b", "", s)
    s = re.sub(r"[@#]\w+", "", s)
    return " ".join(re.findall(r"[a-z]+", s))


@lru_cache(maxsize=1)
def get_stemmer():
    from nltk.stem import PorterStemmer
    return PorterStemmer()


def preprocess(s):
    stemmer = get_stemmer()
    return " ".join(stemmer.stem(w) for w in clean_text(s).split()
                    if w not in ENGLISH_STOP_WORDS)


def tfidf_manual(corpus, doc_index, term):
    # Corpus contains preprocessed strings (or lists of tokens).
    tokens = [doc.split() if isinstance(doc, str) else list(doc) for doc in corpus]
    doc = tokens[doc_index]
    df = sum(term in words for words in tokens)
    if not doc or not df:
        return 0.0
    return doc.count(term) / len(doc) * math.log(len(tokens) / df)


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def embed_texts(texts):
    vectors = np.asarray(get_embedder().encode(list(texts), batch_size=32,
                                               show_progress_bar=False))
    assert vectors.ndim == 2 and vectors.shape[1] == 384
    return vectors


def make_network():
    from torch import nn
    return nn.Sequential(nn.Linear(384, 64), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(64, 6))


@lru_cache(maxsize=1)
def load_router():
    import torch
    checkpoint = torch.load(MODELS / "ticket_mlp_v1.pt", map_location="cpu",
                            weights_only=True)
    if checkpoint["routing"] == "TF-IDF":
        return checkpoint, joblib.load(MODELS / "ticket_tfidf_v1.pkl")
    net = make_network()
    net.load_state_dict(checkpoint["weights"])
    net.eval()
    return checkpoint, net


def classify_ticket(text):
    checkpoint, model = load_router()
    if checkpoint["routing"] == "TF-IDF":
        probs = model.predict_proba([preprocess(text)])[0]
        labels = model.classes_
    else:
        import torch
        with torch.no_grad():
            vector = torch.tensor(embed_texts([clean_text(text)]), dtype=torch.float32)
            probs = torch.softmax(model(vector), dim=1)[0].numpy()
        labels = checkpoint["classes"]
    i = int(np.argmax(probs))
    return str(labels[i]), float(probs[i])


def describe_scores(y, pred, labels):
    scores = classification_report(y, pred, labels=labels, output_dict=True,
                                   zero_division=0)
    table = pd.DataFrame(scores).T.loc[labels, ["precision", "recall", "f1-score"]]
    matrix = pd.DataFrame(confusion_matrix(y, pred, labels=labels),
                          index=labels, columns=labels)
    assert matrix.shape == (6, 6) and (matrix.sum(axis=1) == 30).all()
    return table, matrix, f1_score(y, pred, average="macro")


def main():
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    data = pd.read_csv(ROOT / "data/raw/tickets.csv")
    raw = data.ticket_text.tolist()
    clean = [clean_text(s) for s in raw]
    corpus = [preprocess(s) for s in raw]
    labels = sorted(data.category.unique())
    assert len(data) == 900 and len(labels) == 6
    assert all(re.fullmatch(r"[a-z ]*", s) for s in clean)
    assert all(not re.search(r"\bord\b", s) for s in clean)
    report = ["# Ticket text classification"]

    def add(title, content):
        section = f"## {title}\n\n{content}"
        print(section, flush=True)
        report.append(section)

    sample = data.sample(5, random_state=SEED).index
    examples = pd.DataFrame({"Original": [raw[i] for i in sample],
                             "Cleaned": [clean[i] for i in sample]})
    # Dictionary forms are shown for comparison, not used in the model.
    lemmas = {"delivery": "delivery", "charged": "charge", "received": "receive"}
    stem_examples = pd.DataFrame([
        {"Word": w, "Porter stem": get_stemmer().stem(w), "Lemma": lemma}
        for w, lemma in lemmas.items()
    ])
    assert all(any(w in s.split() for s in clean) for w in lemmas)
    add("Text cleaning", examples.to_markdown(index=False) + "\n\n"
        + stem_examples.to_markdown(index=False)
        + "\n\nPorter stemming was chosen to bring similar word forms together "
        "without needing a separate linguistic model. The stems need not be "
        "dictionary words because the task is routing, not generating text.")

    bow = CountVectorizer().fit_transform(corpus)
    tfidf = TfidfVectorizer().fit_transform(corpus)
    stats = pd.DataFrame([
        {"Matrix": name, "Vocabulary": mat.shape[1], "Shape": str(mat.shape),
         "Zero cells (%)": 100 * (1 - mat.nnz / (mat.shape[0] * mat.shape[1]))}
        for name, mat in [("Bag of Words", bow), ("TF-IDF", tfidf)]
    ])
    term = "refund"
    i = next(i for i, doc in enumerate(corpus) if term in doc.split()
             and len(set(doc.split())) >= 5)
    words = corpus[i].split()
    count, df = words.count(term), sum(term in s.split() for s in corpus)
    top = sorted(set(words), key=lambda w: (-tfidf_manual(corpus, i, w), w))[:5]
    add("Bag of Words and TF-IDF", stats.to_markdown(index=False, floatfmt=".4f")
        + f"\n\nTicket {data.ticket_id.iloc[i]}: {raw[i]}\n\n"
        f"Preprocessed: {corpus[i]}\n\n"
        f"TF = {count}/{len(words)} = {count/len(words):.8f}.  \n"
        f"IDF = ln({len(corpus)}/{df}) = {math.log(len(corpus)/df):.8f}.  \n"
        f"TF-IDF = TF × IDF = {tfidf_manual(corpus, i, term):.8f}.\n\n"
        + pd.DataFrame({"Term": top, "Manual TF-IDF": [
            tfidf_manual(corpus, i, w) for w in top]}).to_markdown(index=False, floatfmt=".8f")
        + "\n\nThese full-corpus matrices are descriptive only; the classifier fits its own vectorizer on training tickets.")

    add("Class balance", data.category.value_counts().sort_index().rename("Count")
        .to_frame().to_markdown())
    train, test = train_test_split(np.arange(len(data)), test_size=0.2,
                                    stratify=data.category, random_state=SEED)
    y = data.category.to_numpy()
    assert len(train) == 720 and len(test) == 180

    # Fit the vectorizer only on the training split.
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                         LogisticRegression(max_iter=1000, random_state=SEED))
    pipe.fit([corpus[i] for i in train], y[train])
    pred1 = pipe.predict([corpus[i] for i in test])
    table1, matrix1, f1_1 = describe_scores(y[test], pred1, labels)
    add("TF-IDF and logistic regression",
        f"720 training and 180 test tickets; stratified split, seed 42.\n\n"
        + table1.to_markdown(floatfmt=".4f") + f"\n\nMacro-F1: {f1_1:.4f}\n\n"
        + matrix1.to_markdown())

    vectors = embed_texts(clean)
    X = torch.tensor(vectors, dtype=torch.float32)
    indices = torch.tensor([labels.index(v) for v in y], dtype=torch.long)
    net = make_network()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003, weight_decay=0.0001)
    losses = []
    net.train()
    for epoch in range(1, 101):
        optimizer.zero_grad()
        logits = net(X[train])
        loss = loss_fn(logits, indices[train])
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            losses.append({"Epoch": epoch, "Training loss": loss.item()})

    net.eval()
    with torch.no_grad():
        train_logits = net(X[train])
        test_logits = net(X[test])
        pred_train = np.array(labels)[train_logits.argmax(1).numpy()]
        pred2 = np.array(labels)[test_logits.argmax(1).numpy()]
        train_loss = loss_fn(train_logits, indices[train]).item()
        test_loss = loss_fn(test_logits, indices[test]).item()
    table2, matrix2, f1_2 = describe_scores(y[test], pred2, labels)
    train_f1 = f1_score(y[train], pred_train, average="macro")
    gap = train_f1 - f1_2
    add("Sentence embeddings and PyTorch",
        f"Embedding shape: {vectors.shape}. Architecture: 384 → 64 → 6 with ReLU "
        "and dropout (0.2). Adam learning rate 0.003, weight decay 0.0001; "
        "dropout and weight decay reduce reliance on individual weights. "
        "CrossEntropyLoss uses raw logits and integer labels. 100 epochs.\n\n"
        + pd.DataFrame(losses).to_markdown(index=False, floatfmt=".6f")
        + "\n\n" + table2.to_markdown(floatfmt=".4f")
        + f"\n\nMacro-F1: {f1_2:.4f}\n\n" + matrix2.to_markdown()
        + f"\n\nLoss changed from {losses[0]['Training loss']:.4f} at epoch 10 "
        f"to {losses[-1]['Training loss']:.4f} at epoch 100; evaluation-mode "
        f"train/test losses are {train_loss:.4f}/{test_loss:.4f}. "
        f"Train macro-F1 {train_f1:.4f} versus test {f1_2:.4f} (gap {gap:.4f}) "
        + ("suggests some overfitting." if gap > 0.05 else
           "does not show a large gap under a 0.05 descriptive tolerance."))

    comparison = pd.DataFrame({"TF-IDF": table1["f1-score"], "MLP": table2["f1-score"]})
    comparison.loc["Macro-F1"] = [f1_1, f1_2]
    chosen = "TF-IDF" if f1_1 >= f1_2 else "MLP"
    predictions = {"TF-IDF": pred1, "MLP": pred2}
    errors, seen = [], set()
    for name in [chosen, "MLP" if chosen == "TF-IDF" else "TF-IDF"]:
        for pos, actual in enumerate(y[test]):
            predicted = predictions[name][pos]
            idx = test[pos]
            if actual == predicted or raw[idx] in seen:
                continue
            seen.add(raw[idx])
            cause = ("Second complaint after 'also' can distract from the main issue."
                     if re.search(r"\balso\b", raw[idx], re.I) else
                     "Likely overlap in complaint vocabulary or an ambiguous phrase.")
            errors.append({"Classifier": name, "Ticket": raw[idx], "True": actual,
                           "Predicted": predicted, "Likely cause": cause})
            if len(errors) >= 5:
                break
        if len(errors) >= 5:
            break
    add("Comparison and error analysis", comparison.to_markdown(floatfmt=".4f")
        + f"\n\nRouting choice: {chosen}, based on held-out macro-F1 "
        "(TF-IDF wins ties for simplicity). This test-set choice is required "
        "by the assignment, so a new test set would be needed for an unbiased estimate.\n\n"
        + pd.DataFrame(errors).to_markdown(index=False)
        + f"\n\nDistinct errors shown: {len(errors)}.")

    MODELS.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS / "ticket_tfidf_v1.pkl", compress=3)
    torch.save({"weights": net.state_dict(), "classes": labels, "routing": chosen},
               MODELS / "ticket_mlp_v1.pt")
    load_router.cache_clear()
    route, confidence = classify_ticket("my order has not arrived and it is late")
    add("Routing check", f"Example: my order has not arrived and it is late\n\n"
        f"Category: {route}; confidence: {confidence:.4f}.")
    (ROOT / "docs/text_report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    assert f1_1 >= 0.85, "TF-IDF macro-F1 is below 0.85."
    assert len(errors) >= 5, "Fewer than five actual distinct errors; inspect the report."
    assert route == "late_delivery", "Routing example did not pass."
    print("Part C checks passed.")


if __name__ == "__main__":
    main()
