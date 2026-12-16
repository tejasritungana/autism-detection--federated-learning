# AI-Based Autism Severity Screening using Federated Learning

A screening tool that predicts autism severity using a model trained with **federated learning**, with a Streamlit web interface.

> **Disclaimer:** This is an educational screening tool. It is not a medical diagnosis. Please consult a qualified doctor.

## Live demo

_[Paste your Streamlit link here after deploying]_

## Problem

_[Write the problem in 2 to 3 lines: who is affected, and why early screening is hard.]_

## Our approach

- Datasets are split across several clients (`Adult.csv`, `Children.csv`, `adolescent.csv`, `Young.csv`).
- Each client trains a local model, and a server combines them into a global model (federated learning), so raw data stays with each client.
- A Streamlit app (`app.py`) takes inputs, predicts severity and creates a PDF report.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `predict.py` | Severity prediction and pattern detection |
| `model.py` | Model definition |
| `datautils.py` | Data loading helpers |
| `server.py` | Federated learning server |
| `client.py` | Federated learning client |
| `global_model.pth` | Saved global model |
| `requirements.txt` | Python libraries |

## How to run

```bash
pip install -r requirements.txt

# Run the web app
streamlit run app.py

# Federated learning (use separate terminals)
python server.py
python client.py
```

## Limitations

- Not a medical device and not a diagnosis.
- Federated learning runs locally; only the prediction app is hosted online.

