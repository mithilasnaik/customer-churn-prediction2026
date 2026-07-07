from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

from .model import load_artifact, predict_label, predict_probability
from .schema import CONTRACTS, INTERNET_SERVICES, PAYMENT_METHODS, YES_NO
from .train import MODEL_PATH


def option_tags(options, selected=None):
    tags = []
    for option in options:
        marker = " selected" if option == selected else ""
        tags.append(f'<option value="{option}"{marker}>{option}</option>')
    return "\n".join(tags)


def page(result=None):
    result_html = ""
    if result:
        result_html = f"""
        <section class="result">
          <h2>Prediction: {result["label"]}</h2>
          <p>Estimated churn probability: <strong>{result["probability"]:.1%}</strong></p>
        </section>
        """

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Customer Churn Predictor</title>
  <style>
    body {{
      margin: 0;
      font-family: Arial, sans-serif;
      background: #f5f7fb;
      color: #1f2937;
    }}
    main {{
      max-width: 900px;
      margin: 0 auto;
      padding: 32px 20px;
    }}
    h1 {{
      margin: 0 0 20px;
      font-size: 32px;
    }}
    form {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      background: white;
      border: 1px solid #d8dee9;
      border-radius: 8px;
      padding: 20px;
    }}
    label {{
      display: grid;
      gap: 6px;
      font-weight: 700;
      font-size: 14px;
    }}
    input, select {{
      min-height: 38px;
      border: 1px solid #b8c2d1;
      border-radius: 6px;
      padding: 8px;
      font-size: 15px;
    }}
    button {{
      align-self: end;
      min-height: 40px;
      border: 0;
      border-radius: 6px;
      background: #2563eb;
      color: white;
      font-weight: 700;
      cursor: pointer;
    }}
    .result {{
      margin: 20px 0;
      padding: 16px 20px;
      background: #ecfdf5;
      border: 1px solid #a7f3d0;
      border-radius: 8px;
    }}
  </style>
</head>
<body>
  <main>
    <h1>Customer Churn Predictor</h1>
    {result_html}
    <form method="post">
      <label>Tenure in months
        <input name="tenure" type="number" min="0" max="72" value="12" required>
      </label>
      <label>Monthly charges
        <input name="monthly_charges" type="number" min="0" step="0.01" value="79.90" required>
      </label>
      <label>Total charges
        <input name="total_charges" type="number" min="0" step="0.01" value="958.80" required>
      </label>
      <label>Contract
        <select name="contract">{option_tags(CONTRACTS)}</select>
      </label>
      <label>Internet service
        <select name="internet_service">{option_tags(INTERNET_SERVICES)}</select>
      </label>
      <label>Payment method
        <select name="payment_method">{option_tags(PAYMENT_METHODS)}</select>
      </label>
      <label>Online security
        <select name="online_security">{option_tags(YES_NO)}</select>
      </label>
      <label>Tech support
        <select name="tech_support">{option_tags(YES_NO)}</select>
      </label>
      <label>Senior citizen
        <select name="senior_citizen">
          <option value="0">No</option>
          <option value="1">Yes</option>
        </select>
      </label>
      <label>Paperless billing
        <select name="paperless_billing">{option_tags(YES_NO)}</select>
      </label>
      <button type="submit">Predict churn</button>
    </form>
  </main>
</body>
</html>"""


class ChurnRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.respond(page())

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        form = parse_qs(self.rfile.read(length).decode("utf-8"))
        row = {
            "tenure": float(form["tenure"][0]),
            "monthly_charges": float(form["monthly_charges"][0]),
            "total_charges": float(form["total_charges"][0]),
            "contract": form["contract"][0],
            "internet_service": form["internet_service"][0],
            "payment_method": form["payment_method"][0],
            "online_security": form["online_security"][0],
            "tech_support": form["tech_support"][0],
            "senior_citizen": int(form["senior_citizen"][0]),
            "paperless_billing": form["paperless_billing"][0],
        }
        artifact = load_artifact(MODEL_PATH)
        probability = predict_probability(row, artifact)
        label = predict_label(row, artifact, artifact.get("threshold", 0.5))
        self.respond(page({"probability": probability, "label": label}))

    def respond(self, html):
        encoded = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):
        return


def main():
    if not MODEL_PATH.exists():
        print("Model not found. Run: python -m src.churn.train")
        return
    server = HTTPServer(("127.0.0.1", 8501), ChurnRequestHandler)
    print("Web app running at http://127.0.0.1:8501")
    server.serve_forever()


if __name__ == "__main__":
    main()
