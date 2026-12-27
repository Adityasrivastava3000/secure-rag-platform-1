"""Model answers to 10 RAG coding questions. Run: python coding_answers.py"""
import math
import re
from collections import Counter

import numpy as np


# Q1. Split text into overlapping chunks.
def chunk_text(text, size=800, overlap=150):
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    chunks = []
    for start in range(0, len(text), size - overlap):
        chunks.append(text[start:start + size])
        if start + size >= len(text):      # this chunk reached the end
            break
    return chunks


# Q2. Find the top-k most similar vectors with cosine similarity, without FAISS.
def cosine_top_k(query, matrix, k=5):
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    scores = matrix @ query / np.maximum(norms, 1e-12)      # avoid dividing by zero
    order = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in order]


# Q3. Write BM25 from scratch.
def bm25_scores(query, docs, k1=1.5, b=0.75):
    tokens = [re.findall(r"\w+", d.lower()) for d in docs]
    avg_len = sum(map(len, tokens)) / len(tokens)
    doc_freq = Counter(word for doc in tokens for word in set(doc))
    scores = []
    for doc in tokens:
        counts, score = Counter(doc), 0.0
        for word in re.findall(r"\w+", query.lower()):
            if word not in counts:
                continue
            idf = math.log(1 + (len(docs) - doc_freq[word] + 0.5) / (doc_freq[word] + 0.5))
            tf = counts[word]
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avg_len))
        scores.append(score)
    return scores


# Q4. Combine two rankings with Reciprocal Rank Fusion.
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


# Q5. Calculate Recall@k and reciprocal rank for one question.
def recall_and_rr(retrieved, relevant, k=5):
    relevant, top = set(relevant), retrieved[:k]
    if not relevant:
        raise ValueError("a question needs at least one relevant chunk")
    recall = len(relevant & set(top)) / len(relevant)
    rr = next((1 / rank for rank, doc in enumerate(top, 1) if doc in relevant), 0.0)
    return recall, rr


# Q6. Keep only the newest version of each document.
def latest_versions(docs):
    def key(doc):
        return tuple(int(part) for part in doc["version"].split("."))   # "10.0" > "9.1"
    newest = {}
    for doc in docs:
        current = newest.get(doc["doc_id"])
        if current is None or key(doc) > key(current):
            newest[doc["doc_id"]] = doc
    return list(newest.values())


# Q7. Return the top-k results a user is allowed to see.
def secure_top_k(ranked, permissions, user_roles, k=5):
    # Unknown document -> empty set -> not allowed. This is "fail closed".
    allowed = [d for d in ranked if permissions.get(d, set()) & user_roles]
    return allowed[:k]                      # filter first, cut second


# Q8. Check the citations in an LLM answer.
def citations_ok(answer, source_count):
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return bool(cited) and cited <= set(range(1, source_count + 1))


# Q9. Fit the best chunks into a token budget.
def fit_budget(ranked_chunks, budget, count_tokens):
    picked, used = [], 0
    for chunk in ranked_chunks:
        cost = count_tokens(chunk)
        if used + cost > budget:
            continue                        # a smaller, later chunk may still fit
        picked.append(chunk)
        used += cost
    return picked


# Q10. Avoid embedding the same text twice.
class CachedEmbedder:
    def __init__(self, embed_batch):
        self.embed_batch, self.cache = embed_batch, {}

    def __call__(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            self.cache.update(zip(missing, self.embed_batch(missing)))
        return [self.cache[t] for t in texts]


def test_all():
    assert chunk_text("abcdefghij", 4, 1) == ["abcd", "defg", "ghij"]
    assert chunk_text("abc", 4, 1) == ["abc"] and chunk_text("", 4, 1) == []

    top = cosine_top_k(np.array([1.0, 0]), np.array([[0, 1.0], [2, 0], [1, 1]]), k=2)
    assert [i for i, _ in top] == [1, 2] and abs(top[0][1] - 1) < 1e-9

    docs = ["annual leave is 18 days", "password rotation every 90 days", "travel by economy class"]
    scores = bm25_scores("annual leave", docs)
    assert scores[0] > 0 and scores[1] == scores[2] == 0

    assert rrf([["a", "b", "c"], ["b", "c", "a"]]) == ["b", "a", "c"]
    assert recall_and_rr(["x", "a", "y"], ["a", "b"]) == (0.5, 0.5)

    docs = [{"doc_id": "LV", "version": "9.1"}, {"doc_id": "LV", "version": "10.0"}]
    assert latest_versions(docs) == [docs[1]]

    perms = {"salary": {"hr"}, "leave": {"all"}, "travel": {"all"}}
    assert secure_top_k(["salary", "unknown", "leave", "travel"], perms, {"all"}, k=2) == ["leave", "travel"]

    assert citations_ok("18 days [1]", 2)
    assert not citations_ok("18 days [7]", 2) and not citations_ok("18 days", 2)
    assert fit_budget(["aaaa", "bbbbbb", "cc"], 7, len) == ["aaaa", "cc"]

    calls = []
    embed = CachedEmbedder(lambda batch: calls.append(batch) or [len(t) for t in batch])
    assert embed(["hi", "hey", "hi"]) == [2, 3, 2] and embed(["hey"]) == [3]
    assert calls == [["hi", "hey"]]
    print("All 10 answers pass.")


if __name__ == "__main__":
    test_all()
