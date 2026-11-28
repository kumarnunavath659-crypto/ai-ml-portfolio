import argparse
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def answer(document, question):
    chunks = [x.strip() for x in document.splitlines() if x.strip()]
    if not chunks:
        return "No document content."
    try:
        vectorizer = TfidfVectorizer().fit(chunks)
    except ValueError:
        return "No searchable content."
    scores = cosine_similarity(vectorizer.transform([question]), vectorizer.transform(chunks))[0]
    i = int(scores.argmax())
    return chunks[i] if scores[i] > 0 else "No matching passage found."

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("document", type=Path)
    p.add_argument("question")
    a = p.parse_args()
    print(answer(a.document.read_text(), a.question))
