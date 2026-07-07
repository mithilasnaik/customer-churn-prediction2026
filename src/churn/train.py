import json
from pathlib import Path

from .data_generator import DEFAULT_OUTPUT, generate_dataset
from .model import (
    evaluate,
    fit_preprocessor,
    load_rows,
    predict_probability,
    save_artifact,
    target_values,
    train_logistic_regression,
    train_test_split,
    transform_rows,
)

MODEL_PATH = Path("models/churn_model.json")
REPORT_PATH = Path("reports/metrics.json")


def train(dataset_path=DEFAULT_OUTPUT, model_path=MODEL_PATH, report_path=REPORT_PATH):
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        generate_dataset(dataset_path)

    rows = load_rows(dataset_path)
    train_rows, test_rows = train_test_split(rows)
    preprocessor = fit_preprocessor(train_rows)
    train_features = transform_rows(train_rows, preprocessor)
    train_labels = target_values(train_rows)

    model = train_logistic_regression(train_features, train_labels)
    artifact = {
        "model_type": "logistic_regression_from_scratch",
        "threshold": 0.5,
        "preprocessor": preprocessor,
        "model": model,
    }

    probabilities = [predict_probability(row, artifact) for row in test_rows]
    metrics = evaluate(target_values(test_rows), probabilities)

    save_artifact(model_path, artifact)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump(metrics, report_file, indent=2)

    return metrics


def main():
    metrics = train()
    print("Training complete")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Report saved to: {REPORT_PATH}")
    for key, value in metrics.items():
        if key != "confusion_matrix":
            print(f"{key}: {value:.3f}")
    print(f"confusion_matrix: {metrics['confusion_matrix']}")


if __name__ == "__main__":
    main()
