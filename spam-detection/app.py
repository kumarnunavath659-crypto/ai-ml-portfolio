import argparse
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

messages = ["claim your free prize", "win cash now", "urgent offer click here", "free lottery reward", "exclusive prize offer", "claim cash reward", "meeting at noon", "please send notes", "see you tomorrow", "class starts today", "project meeting tomorrow", "send the report"]
labels = ["spam"]*6 + ["ham"]*6

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("message")
    a = p.parse_args()
    model = make_pipeline(TfidfVectorizer(), MultinomialNB())
    model.fit(messages, labels)
    print(model.predict([a.message])[0])
