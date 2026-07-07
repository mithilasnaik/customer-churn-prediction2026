import unittest

from src.churn.model import (
    evaluate,
    fit_preprocessor,
    predict_probability,
    target_values,
    train_logistic_regression,
    transform_rows,
)


SAMPLE_ROWS = [
    {
        "tenure": "1",
        "monthly_charges": "95",
        "total_charges": "95",
        "contract": "Month-to-month",
        "internet_service": "Fiber optic",
        "payment_method": "Electronic check",
        "online_security": "No",
        "tech_support": "No",
        "senior_citizen": "1",
        "paperless_billing": "Yes",
        "churn": "Yes",
    },
    {
        "tenure": "60",
        "monthly_charges": "45",
        "total_charges": "2700",
        "contract": "Two year",
        "internet_service": "DSL",
        "payment_method": "Credit card",
        "online_security": "Yes",
        "tech_support": "Yes",
        "senior_citizen": "0",
        "paperless_billing": "No",
        "churn": "No",
    },
]


class ModelTests(unittest.TestCase):
    def test_transform_rows_creates_numeric_vectors(self):
        preprocessor = fit_preprocessor(SAMPLE_ROWS)
        vectors = transform_rows(SAMPLE_ROWS, preprocessor)
        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), len(preprocessor["feature_names"]))
        self.assertTrue(all(isinstance(value, float) for value in vectors[0]))

    def test_training_outputs_probability(self):
        preprocessor = fit_preprocessor(SAMPLE_ROWS)
        vectors = transform_rows(SAMPLE_ROWS, preprocessor)
        labels = target_values(SAMPLE_ROWS)
        model = train_logistic_regression(vectors, labels, epochs=50)
        artifact = {"preprocessor": preprocessor, "model": model}
        probability = predict_probability(SAMPLE_ROWS[0], artifact)
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)

    def test_evaluate_returns_metrics(self):
        metrics = evaluate([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.4])
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["confusion_matrix"]["tp"], 2)


if __name__ == "__main__":
    unittest.main()
