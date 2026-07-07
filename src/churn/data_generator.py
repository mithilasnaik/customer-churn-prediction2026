import csv
import math
import random
from pathlib import Path

from .schema import (
    CONTRACTS,
    INTERNET_SERVICES,
    PAYMENT_METHODS,
    YES_NO,
    TARGET,
)

DEFAULT_OUTPUT = Path("data/customer_churn.csv")


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def choose_weighted(options):
    values, weights = zip(*options)
    return random.choices(values, weights=weights, k=1)[0]


def make_customer(customer_id):
    tenure = random.randint(0, 72)
    senior_citizen = 1 if random.random() < 0.16 else 0
    contract = choose_weighted(
        [
            ("Month-to-month", 0.55),
            ("One year", 0.25),
            ("Two year", 0.20),
        ]
    )
    internet_service = choose_weighted(
        [
            ("DSL", 0.35),
            ("Fiber optic", 0.45),
            ("No", 0.20),
        ]
    )
    payment_method = choose_weighted(
        [
            ("Electronic check", 0.38),
            ("Mailed check", 0.18),
            ("Bank transfer", 0.22),
            ("Credit card", 0.22),
        ]
    )
    online_security = random.choice(YES_NO) if internet_service != "No" else "No"
    tech_support = random.choice(YES_NO) if internet_service != "No" else "No"
    paperless_billing = choose_weighted([("Yes", 0.62), ("No", 0.38)])

    base_charge = 22.0
    if internet_service == "DSL":
        base_charge += 28.0
    elif internet_service == "Fiber optic":
        base_charge += 50.0
    if online_security == "Yes":
        base_charge += 6.0
    if tech_support == "Yes":
        base_charge += 8.0

    monthly_charges = round(max(18.0, random.gauss(base_charge, 9.0)), 2)
    total_charges = round(monthly_charges * max(1, tenure) + random.gauss(0, 50), 2)
    total_charges = max(total_charges, monthly_charges)

    risk_score = -1.25
    risk_score += 1.25 if contract == "Month-to-month" else -0.65
    risk_score += 0.65 if internet_service == "Fiber optic" else 0.0
    risk_score += 0.55 if payment_method == "Electronic check" else -0.20
    risk_score += 0.45 if online_security == "No" else -0.35
    risk_score += 0.50 if tech_support == "No" else -0.45
    risk_score += 0.35 if paperless_billing == "Yes" else -0.10
    risk_score += 0.35 if senior_citizen else 0.0
    risk_score += min(monthly_charges / 130.0, 1.0) * 0.55
    risk_score -= min(tenure / 72.0, 1.0) * 1.45

    churn = "Yes" if random.random() < sigmoid(risk_score) else "No"

    return {
        "customer_id": f"C{customer_id:05d}",
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": round(total_charges, 2),
        "contract": contract,
        "internet_service": internet_service,
        "payment_method": payment_method,
        "online_security": online_security,
        "tech_support": tech_support,
        "senior_citizen": senior_citizen,
        "paperless_billing": paperless_billing,
        TARGET: churn,
    }


def generate_dataset(path=DEFAULT_OUTPUT, rows=2500, seed=42):
    random.seed(seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    customers = [make_customer(index + 1) for index in range(rows)]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(customers[0].keys()))
        writer.writeheader()
        writer.writerows(customers)
    return path


def main():
    path = generate_dataset()
    print(f"Generated dataset: {path}")


if __name__ == "__main__":
    main()
