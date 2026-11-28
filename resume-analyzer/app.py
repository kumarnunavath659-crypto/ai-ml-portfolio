import argparse
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def score(resume, job):
    if not resume.strip() or not job.strip():
        return 0.0
    try:
        vectors = TfidfVectorizer().fit_transform([resume, job])
    except ValueError:
        return 0.0
    return float(cosine_similarity(vectors[0], vectors[1])[0, 0])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("resume", type=Path)
    p.add_argument("job", type=Path)
    args = p.parse_args()
    print(f"Text similarity: {score(args.resume.read_text(), args.job.read_text()):.1%}")
