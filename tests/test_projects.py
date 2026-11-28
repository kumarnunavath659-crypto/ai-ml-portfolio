from pathlib import Path
import runpy
import pytest

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def score():
    return runpy.run_path(str(ROOT / "resume-analyzer/app.py"))["score"]

def test_identical_resume(score):
    assert score("Python SQL", "Python SQL") == pytest.approx(1)

def test_unrelated_resume(score):
    assert score("Python", "Cooking") == pytest.approx(0)

def test_empty_resume(score):
    assert score("", "Python") == 0

def test_document_retrieval():
    answer = runpy.run_path(str(ROOT / "document-chatbot/app.py"))["answer"]
    assert answer("Python is a language.\nSolar panels generate electricity.", "solar") == "Solar panels generate electricity."
    assert answer("", "solar") == "No document content."

def test_digit_model():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    X,y=load_digits(return_X_y=True)
    a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    assert make_pipeline(StandardScaler(),SVC()).fit(a,c).score(b,d) > .85
