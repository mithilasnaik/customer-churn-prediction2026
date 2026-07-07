import argparse

from .model import load_artifact, predict_label, predict_probability
from .train import MODEL_PATH


def build_parser():
    parser = argparse.ArgumentParser(description="Predict customer churn risk.")
    parser.add_argument("--tenure", type=float, required=True)
    parser.add_argument("--monthly-charges", type=float, required=True)
    parser.add_argument("--total-charges", type=float, required=True)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--internet-service", required=True)
    parser.add_argument("--payment-method", required=True)
    parser.add_argument("--online-security", required=True)
    parser.add_argument("--tech-support", required=True)
    parser.add_argument("--senior-citizen", type=int, choices=[0, 1], required=True)
    parser.add_argument("--paperless-billing", required=True)
    parser.add_argument("--model-path", default=str(MODEL_PATH))
    return parser


def args_to_row(args):
    return {
        "tenure": args.tenure,
        "monthly_charges": args.monthly_charges,
        "total_charges": args.total_charges,
        "contract": args.contract,
        "internet_service": args.internet_service,
        "payment_method": args.payment_method,
        "online_security": args.online_security,
        "tech_support": args.tech_support,
        "senior_citizen": args.senior_citizen,
        "paperless_billing": args.paperless_billing,
    }


def main():
    args = build_parser().parse_args()
    artifact = load_artifact(args.model_path)
    row = args_to_row(args)
    probability = predict_probability(row, artifact)
    label = predict_label(row, artifact, artifact.get("threshold", 0.5))
    print(f"Prediction: {label}")
    print(f"Churn probability: {probability:.2%}")


if __name__ == "__main__":
    main()
