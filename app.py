import csv
import os
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    cgpa = float(request.form["cgpa"])
    internships = int(request.form["internships"])
    projects = int(request.form["projects"])
    coding = float(request.form["coding"])
    communication = float(request.form["communication"])

    # Input Validation
    if cgpa < 0 or cgpa > 10:
        return render_template("index.html", prediction="CGPA must be between 0 and 10.")

    if coding < 0 or coding > 100:
        return render_template("index.html", prediction="Coding Score must be between 0 and 100.")

    if communication < 0 or communication > 100:
        return render_template("index.html", prediction="Communication Score must be between 0 and 100.")

    if internships < 0:
        return render_template("index.html", prediction="Internships cannot be negative.")

    if projects < 0:
        return render_template("index.html", prediction="Academic Projects cannot be negative.")

    # Prediction
    prediction = model.predict([[cgpa, internships, projects, coding, communication]])

    probability = model.predict_proba([[cgpa, internships, projects, coding, communication]])[0]
    confidence = max(probability) * 100

    if prediction[0] == 1:
        result = "Placed"
        result_class = "placed"
    else:
        result = "Not Placed"
        result_class = "not-placed"

    # Save user data
    file_exists = os.path.isfile("user_data.csv")

    with open("user_data.csv", "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "CGPA",
                "Internships",
                "Projects",
                "CodingScore",
                "Communication",
                "Prediction",
                "Confidence"
            ])

        writer.writerow([
            cgpa,
            internships,
            projects,
            coding,
            communication,
            result,
            f"{confidence:.2f}%"
        ])

    return render_template(
        "index.html",
        prediction=result,
        confidence=f"{confidence:.2f}",
        result_class=result_class
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
