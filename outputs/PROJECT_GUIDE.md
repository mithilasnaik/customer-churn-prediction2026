# Customer Churn Prediction Project Guide

The complete project has been created in:

`/Users/mithilasnaik/Documents/Codex/2026-07-05/end-to-end-customer-churn-prediction`

Open it in VS Code on macOS:

```bash
cd /Users/mithilasnaik/Documents/Codex/2026-07-05/end-to-end-customer-churn-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
code .
```

Run the project:

```bash
python -m src.churn.data_generator
python -m src.churn.train
python -m unittest discover -s tests
python -m src.churn.web_app
streamlit run app.py
```

The trained model is saved to `models/churn_model.json`, and metrics are saved to `reports/metrics.json`.
