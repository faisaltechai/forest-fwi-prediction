from flask import Flask, request, render_template
import pickle
import numpy as np

# Load model and scaler
ridge_model = pickle.load(open("models/ridge.pkl", "rb"))
scaler_model = pickle.load(open("models/Scaler.pkl", "rb"))

# Create Flask app
app = Flask(__name__)


# Home page
@app.route("/")
def index():
    return render_template("home.html")


# Prediction route
@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():

    if request.method == "POST":
        try:
            # Get form values
            Temperature = float(request.form.get("Temperature"))
            RH = float(request.form.get("RH"))
            Ws = float(request.form.get("Ws"))
            Rain = float(request.form.get("Rain"))
            FFMC = float(request.form.get("FFMC"))
            DMC = float(request.form.get("DMC"))
            ISI = float(request.form.get("ISI"))
            Classes = float(request.form.get("Classes"))
            Region = float(request.form.get("Region"))

            # Convert to numpy array
            data = np.array([[
                Temperature,
                RH,
                Ws,
                Rain,
                FFMC,
                DMC,
                ISI,
                Classes,
                Region
            ]])

            # Scale input
            scaled_data = scaler_model.transform(data)

            # Predict
            result = ridge_model.predict(scaled_data)[0]

            return render_template(
                "home.html",
                result=round(result, 2)
            )

        except Exception as e:
            return render_template(
                "home.html",
                result=f"Error: {str(e)}"
            )

    return render_template("home.html")


# Run app (IMPORTANT for Render)
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)