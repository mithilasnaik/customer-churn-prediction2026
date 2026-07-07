# End-to-End Customer Churn Prediction

A complete machine learning project for predicting whether a subscription customer is likely to churn. The project is designed for VS Code on macOS and keeps the core training pipeline dependency-light so it runs with standard Python.

## What This Project Includes

- Synthetic telecom customer dataset generation
- Feature preprocessing for numeric and categorical fields
- Logistic regression model trained from scratch
- Model evaluation with accuracy, precision, recall, F1, ROC AUC, and confusion matrix
- Saved model artifact for repeatable predictions
- Command-line prediction script
- Streamlit dashboard for interactive predictions
- Unit tests for preprocessing and model behavior

## Project Structure

```text
.
├── app.py                    # Streamlit app
├── data/                     # Generated CSV dataset
├── models/                   # Saved model artifact
├── reports/                  # Evaluation metrics
├── src/churn/                # Reusable project package
├── tests/                    # Unit tests
├── requirements.txt          # Optional UI/dev dependency
└── README.md
```

## Setup in VS Code on Mac

1. Open Terminal and go to this folder:

   ```bash
   cd /Users/mithilasnaik/Documents/Codex/2026-07-05/end-to-end-customer-churn-prediction
   ```

2. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the optional app dependency:

   ```bash
   pip install -r requirements.txt
   ```

4. Open the project in VS Code:

   ```bash
   code .
   ```

5. In VS Code, select the Python interpreter from `.venv`.

## Run the Full Pipeline

Generate data:

```bash
python -m src.churn.data_generator
```

Train and evaluate the model:

```bash
python -m src.churn.train
```

Make one prediction from the command line:

```bash
python -m src.churn.predict \
  --tenure 6 \
  --monthly-charges 89.9 \
  --total-charges 539.4 \
  --contract Month-to-month \
  --internet-service Fiber optic \
  --payment-method "Electronic check" \
  --online-security No \
  --tech-support No \
  --senior-citizen 1 \
  --paperless-billing Yes
```

Run the Streamlit app:

```bash
streamlit run app.py
```

Or run the no-install web app:

```bash
python -m src.churn.web_app
```

Then open `http://127.0.0.1:8501`.

## Run Tests

```bash
python -m unittest discover -s tests
```

## Notes

This project uses generated data so it can run anywhere without downloading a dataset. The patterns are realistic enough for learning: shorter tenure, month-to-month contracts, electronic checks, fiber service, missing support services, and higher monthly charges all increase churn risk.
