import csv
import json
import math
import random
from pathlib import Path

from .schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET


def load_rows(path):
    with Path(path).open("r", newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def train_test_split(rows, test_size=0.2, seed=42):
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    split_at = int(len(shuffled) * (1 - test_size))
    return shuffled[:split_at], shuffled[split_at:]


def fit_preprocessor(rows):
    numeric_stats = {}
    for feature in NUMERIC_FEATURES:
        values = [float(row[feature]) for row in rows]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        std = math.sqrt(variance) or 1.0
        numeric_stats[feature] = {"mean": mean, "std": std}

    categories = {
        feature: sorted({row[feature] for row in rows})
        for feature in CATEGORICAL_FEATURES
    }
    feature_names = list(NUMERIC_FEATURES)
    for feature in CATEGORICAL_FEATURES:
        feature_names.extend(f"{feature}={category}" for category in categories[feature])

    return {
        "numeric_stats": numeric_stats,
        "categories": categories,
        "feature_names": feature_names,
    }


def transform_row(row, preprocessor):
    values = []
    for feature in NUMERIC_FEATURES:
        stats = preprocessor["numeric_stats"][feature]
        values.append((float(row[feature]) - stats["mean"]) / stats["std"])

    for feature in CATEGORICAL_FEATURES:
        row_value = row[feature]
        for category in preprocessor["categories"][feature]:
            values.append(1.0 if row_value == category else 0.0)
    return values


def transform_rows(rows, preprocessor):
    return [transform_row(row, preprocessor) for row in rows]


def target_values(rows):
    return [1 if row[TARGET] == "Yes" else 0 for row in rows]


def sigmoid(value):
    if value < -500:
        return 0.0
    if value > 500:
        return 1.0
    return 1.0 / (1.0 + math.exp(-value))


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def train_logistic_regression(features, labels, learning_rate=0.08, epochs=900, l2=0.001):
    weights = [0.0 for _ in features[0]]
    bias = 0.0
    count = len(features)

    for _ in range(epochs):
        grad_weights = [0.0 for _ in weights]
        grad_bias = 0.0

        for vector, label in zip(features, labels):
            prediction = sigmoid(dot(weights, vector) + bias)
            error = prediction - label
            grad_bias += error
            for index, value in enumerate(vector):
                grad_weights[index] += error * value

        for index in range(len(weights)):
            regularization = l2 * weights[index]
            weights[index] -= learning_rate * ((grad_weights[index] / count) + regularization)
        bias -= learning_rate * (grad_bias / count)

    return {"weights": weights, "bias": bias}


def predict_probability(row, artifact):
    vector = transform_row(row, artifact["preprocessor"])
    return sigmoid(dot(artifact["model"]["weights"], vector) + artifact["model"]["bias"])


def predict_label(row, artifact, threshold=0.5):
    return "Yes" if predict_probability(row, artifact) >= threshold else "No"


def confusion_matrix(labels, predictions):
    matrix = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    for label, prediction in zip(labels, predictions):
        if label == 1 and prediction == 1:
            matrix["tp"] += 1
        elif label == 0 and prediction == 0:
            matrix["tn"] += 1
        elif label == 0 and prediction == 1:
            matrix["fp"] += 1
        elif label == 1 and prediction == 0:
            matrix["fn"] += 1
    return matrix


def roc_auc_score(labels, probabilities):
    paired = sorted(zip(probabilities, labels), key=lambda item: item[0])
    positive_count = sum(labels)
    negative_count = len(labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        return 0.0

    rank_sum = 0.0
    index = 0
    while index < len(paired):
        end = index
        while end + 1 < len(paired) and paired[end + 1][0] == paired[index][0]:
            end += 1
        average_rank = (index + 1 + end + 1) / 2
        for rank_index in range(index, end + 1):
            if paired[rank_index][1] == 1:
                rank_sum += average_rank
        index = end + 1

    return (rank_sum - positive_count * (positive_count + 1) / 2) / (
        positive_count * negative_count
    )


def evaluate(labels, probabilities, threshold=0.5):
    predictions = [1 if probability >= threshold else 0 for probability in probabilities]
    matrix = confusion_matrix(labels, predictions)
    total = len(labels)
    accuracy = (matrix["tp"] + matrix["tn"]) / total
    precision = matrix["tp"] / max(matrix["tp"] + matrix["fp"], 1)
    recall = matrix["tp"] / max(matrix["tp"] + matrix["fn"], 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc_score(labels, probabilities),
        "confusion_matrix": matrix,
    }


def save_artifact(path, artifact):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as json_file:
        json.dump(artifact, json_file, indent=2)


def load_artifact(path):
    with Path(path).open("r", encoding="utf-8") as json_file:
        return json.load(json_file)
