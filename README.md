# AI & Machine Learning Portfolio

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Machine Learning](https://img.shields.io/badge/ML-scikit--learn-orange)

A learning portfolio exploring applied machine learning, natural language processing and electrical demand forecasting with Python.

## Live demo

[Launch the AI & Machine Learning Lab](https://ai-ml-portfolio-kumar.streamlit.app)

## Projects

| Project | Method | Data |
|---|---|---|
| [Resume Analyzer](resume-analyzer/) | TF-IDF, cosine similarity | User-provided text |
| [Electricity Demand Prediction](electricity-demand/) | Random forest regression | Synthetic hourly data |
| [Document Chatbot](document-chatbot/) | Extractive text retrieval | User-provided text |
| [Digit Recognition](digit-recognition/) | Support vector machine | scikit-learn digits |
| [Spam Detection](spam-detection/) | Naive Bayes | Toy examples |

## Quick start

Clone this repository, then run:

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS/Linux or `.venv\\Scripts\\activate` on Windows Command Prompt.

```bash
pip install -r requirements.txt
python digit-recognition/app.py
python electricity-demand/app.py
```

See each project README for usage and limitations.

## Learning goals

- Text preprocessing and feature extraction
- Classification and regression
- Held-out evaluation and baseline comparison
- Reproducible Python workflows

## Status

Educational starter implementations. The Streamlit dashboard has been deployed; full runtime testing is pending. No production readiness or benchmark claims are made.

## Interactive dashboard

After installing dependencies, run `streamlit run dashboard.py` to explore all five projects in a browser. For hosting, connect this repository to Streamlit Community Cloud and select `dashboard.py` as the entry point. The deployed demo is linked above; full runtime verification is pending.

## PDF question answering

The dashboard includes PDF retrieval using TF-IDF and optional document-specific latent semantic analysis (TruncatedSVD), with extractive answers and page references. Optional OpenAI API mode uses embeddings and generated answers with user consent and a user-provided key. API charges may apply. Local retrieval was demonstrated; the LSA upgrade and API mode require further runtime testing. Text PDFs only; first 50 pages and 150 passages.
