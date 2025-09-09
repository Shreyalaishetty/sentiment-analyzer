from flask import Flask, render_template, request, redirect, url_for, send_file
from transformers import pipeline
import pandas as pd
import os
from datetime import datetime
import plotly.express as px
import torch

# -----------------------
# Configuration
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_CSV = os.path.join(DATA_DIR, "results.csv")

# Use CardiffNLP model (3-class: negative, neutral, positive)
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
REVISION = None  # no need for revision

# -----------------------
# App & model init
# -----------------------
app = Flask(__name__)

# Auto-detect device: GPU if available, else CPU
device = 0 if torch.cuda.is_available() else -1
print(f"Device set to use {'GPU' if device == 0 else 'CPU'}")

# Load Hugging Face sentiment pipeline
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model=MODEL_NAME,
    revision=REVISION,
    device=device
)

# Ensure data folder exists and CSV has header
os.makedirs(DATA_DIR, exist_ok=True)
if not os.path.exists(RESULTS_CSV):
    pd.DataFrame(columns=["text", "label", "score", "timestamp"]).to_csv(RESULTS_CSV, index=False)

# -----------------------
# Helpers
# -----------------------
def append_row_to_csv(row: dict):
    df = pd.DataFrame([row])
    df.to_csv(RESULTS_CSV, mode="a", header=not os.path.exists(RESULTS_CSV) or os.path.getsize(RESULTS_CSV) == 0, index=False)

def analyze_text(text: str):
    res = sentiment_analyzer(text)[0]
    label_map = {
        "LABEL_0": "NEGATIVE",
        "LABEL_1": "NEUTRAL",
        "LABEL_2": "POSITIVE"
    }
    label = label_map.get(res["label"], res["label"])
    return label, float(res["score"])

# -----------------------
# Routes
# -----------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # 1) CSV upload
        file = request.files.get("file")
        if file and file.filename:
            try:
                df = pd.read_csv(file)
            except Exception as e:
                return f"Failed to read CSV: {e}", 400
            if "text" not in df.columns:
                return "CSV must contain a column named 'text'.", 400

            rows = []
            for t in df["text"].astype(str).tolist():
                label, score = analyze_text(t)
                rows.append({
                    "text": t,
                    "label": label,
                    "score": score,
                    "timestamp": datetime.utcnow().isoformat()
                })
            pd.DataFrame(rows).to_csv(RESULTS_CSV, mode="a", header=not os.path.exists(RESULTS_CSV) or os.path.getsize(RESULTS_CSV) == 0, index=False)
            return redirect(url_for("all_reviews"))

        # 2) Single text analyze
        text = request.form.get("text")
        if text:
            label, score = analyze_text(text)
            append_row_to_csv({
                "text": text,
                "label": label,
                "score": score,
                "timestamp": datetime.utcnow().isoformat()
            })
            return render_template("results.html", text=text, label=label, score=round(score, 3))
    return render_template("index.html")

@app.route("/all")
def all_reviews():
    if not os.path.exists(RESULTS_CSV) or os.path.getsize(RESULTS_CSV) == 0:
        return render_template("all.html", table_html=None, chart_html=None, message="No reviews stored yet.")
    df = pd.read_csv(RESULTS_CSV)
    table_html = df.to_html(classes="table table-striped", index=False, escape=False)

    try:
        fig = px.pie(df, names="label", title="Sentiment Distribution")
        chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn')
    except Exception:
        chart_html = None

    return render_template("all.html", table_html=table_html, chart_html=chart_html, message=None)

@app.route("/download")
def download():
    if os.path.exists(RESULTS_CSV):
        return send_file(RESULTS_CSV, as_attachment=True)
    return "No results to download.", 404

# -----------------------
# Run server
# -----------------------
if __name__ == "__main__":
    app.run(debug=True)



