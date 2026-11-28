# AI & Machine Learning Portfolio

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Machine Learning](https://img.shields.io/badge/ML-scikit--learn-orange)

A learning portfolio exploring applied machine learning, natural language processing and electrical demand forecasting with Python.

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

Educational starter implementations. Runtime testing and deployment are pending. No production readiness or benchmark claims are made.

## Interactive dashboard

After installing dependencies, run `streamlit run dashboard.py` to explore all five projects in a browser. For hosting, connect this repository to Streamlit Community Cloud and select `dashboard.py` as the entry point. Deployment and runtime verification are pending.
