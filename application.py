from flask import Flask, request, render_template
import pickle
import numpy as np

# Load model and scaler (adjust paths if needed)
ridge_model = pickle.load(open("models/ridge.pkl", 'rb'))
scaler_model = pickle.load(open("models/Scaler.pkl", 'rb'))

application = Flask(__name__)
app = application


@app.route("/")
def index():
    # Just redirect or render the form directly from home.html
    return render_template('home.html')


@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == "POST":
        try:
            Temperature = float(request.form.get('Temperature'))
            RH = float(request.form.get('RH'))
            Ws = float(request.form.get('Ws'))
            Rain = float(request.form.get('Rain'))
            FFMC = float(request.form.get('FFMC'))
            DMC = float(request.form.get('DMC'))
            ISI = float(request.form.get('ISI'))
            Classes = float(request.form.get('Classes'))
            Region = float(request.form.get('Region'))

            data = np.array([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])

            
            scaled_data = scaler_model.transform(data)

            
            result = ridge_model.predict(scaled_data)[0]

            return render_template('home.html', result=round(result, 2))

        except Exception as e:
            # Return error message on failure
            return render_template('home.html', result=f"Error: {str(e)}")
    else:
        return render_template('home.html')


if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True)