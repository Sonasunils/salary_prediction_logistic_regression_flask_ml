from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("salary_model.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction_text = ""

    if request.method == "POST":
        experience = float(request.form["experience"])
        age = int(request.form["age"])
        education = int(request.form["education"])

        input_data = np.array([[experience, age, education]])
        prediction = model.predict(input_data)[0]

        if prediction == 1:
            prediction_text = "✅ High Salary"
        else:
            prediction_text = "❌ Low Salary"

    return render_template("index.html", prediction=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
