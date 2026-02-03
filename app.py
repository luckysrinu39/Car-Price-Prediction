from flask import Flask, render_template, request, send_file, session
import pandas as pd
import pickle
from io import BytesIO, StringIO
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import csv

app = Flask(__name__)
app.secret_key = "supersecretkey"  # Needed for session

# Load model and metadata
model = pickle.load(open("model.pkl", "rb"))
meta = pickle.load(open("meta.pkl", "rb"))

categorical = meta["categorical"]
numerical = meta["numerical"]
unique_values = meta["unique_values"]
model_accuracy = float(meta["accuracy"])   # ✅ ensure Python float
avg_error = float(meta["mae"])             # ✅ ensure Python float


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/report")
def report():
    return render_template("form.html",
                           categorical=categorical,
                           numerical=numerical,
                           unique_values=unique_values)


@app.route("/predict", methods=["POST"])
def predict():
    input_data = request.form.to_dict()

    # Convert numerics properly
    df_input = pd.DataFrame([input_data])
    for col in numerical:
        df_input[col] = pd.to_numeric(df_input[col], errors="coerce")

    # Convert prediction → float
    prediction = float(model.predict(df_input)[0])

    # save prediction + inputs in session (JSON-safe types only)
    session["last_prediction"] = {
        "inputs": input_data,
        "prediction": round(prediction, 2),
        "accuracy": model_accuracy,
        "error": avg_error
    }

    return render_template("result.html",
                           prediction=round(prediction, 2),
                           accuracy=model_accuracy,
                           error=avg_error)


@app.route("/download_report", methods=["GET"])
def download_report():
    data = session.get("last_prediction", None)
    if not data:
        return "No prediction available to generate report", 400

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    pdf.setTitle("Car Price Prediction Report")

    # Title
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(180, 750, "Car Price Prediction Report")

    # Prediction details
    pdf.setFont("Helvetica", 12)
    pdf.drawString(100, 710, f"Predicted Car Price: ₹ {data['prediction']:,.2f}")
    pdf.drawString(100, 690, f"Model Accuracy: {data['accuracy']:.2f}% (R² Score)")
    pdf.drawString(100, 670, f"Average Error: ~₹ {data['error']:,.2f}")

    # User inputs table
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(100, 640, "User Inputs:")
    pdf.setFont("Helvetica", 11)

    y = 620
    for key, value in data["inputs"].items():
        pdf.drawString(120, y, f"- {key}: {value}")
        y -= 18
        if y < 80:
            pdf.showPage()
            pdf.setFont("Helvetica", 11)
            y = 750

    pdf.save()
    buffer.seek(0)

    return send_file(buffer, as_attachment=True,
                     download_name="Car_Price_Report.pdf",
                     mimetype="application/pdf")


@app.route("/download_csv", methods=["GET"])
def download_csv():
    data = session.get("last_prediction", None)
    if not data:
        return "No prediction available to generate report", 400

    buffer = StringIO()
    writer = csv.writer(buffer)

    writer.writerow(["Feature", "Value"])
    for key, value in data["inputs"].items():
        writer.writerow([key, value])

    writer.writerow([])
    writer.writerow(["Predicted Price", data["prediction"]])
    writer.writerow(["Model Accuracy (%)", data["accuracy"]])
    writer.writerow(["Average Error", data["error"]])

    buffer.seek(0)

    return send_file(
        BytesIO(buffer.getvalue().encode("utf-8")),
        as_attachment=True,
        download_name="Car_Price_Report.csv",
        mimetype="text/csv"
    )


if __name__ == "__main__":
    app.run(debug=True)
