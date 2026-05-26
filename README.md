# Forest Fire Weather Index (FWI) Prediction

## Overview

This project focuses on predicting the **Fire Weather Index (FWI)** using Machine Learning. The objective is to estimate fire risk levels based on environmental and weather-related parameters.

The project follows a structured pipeline including data preprocessing, feature engineering, model training, and deployment through a Flask-based web application.

---
**Predict wildfire risk in real time using machine learning.**

[🚀 Try the Live App](https://forest-fwi-prediction.onrender.com/predictdata) · [🐛 Report a Bug](https://github.com/faisaltechai/ML-Project/issues)
## Project Workflow

### Data Preparation

The dataset was cleaned and processed to handle missing values and ensure consistency. Relevant features were selected to prepare the data for training.

### Feature Engineering

Feature transformations were applied to improve model performance and capture important patterns influencing the Fire Weather Index.

### Model Training

A Ridge Regression model was trained using scaled features. The trained model and scaler were saved and later used in the application for prediction.

### Deployment

The trained model is integrated into a Flask application, allowing users to input values through a web interface and receive predictions.

---

## Project Structure

```
ML-Project/
│
├── models/
│   ├── ridge.pkl
│   └── Scaler.pkl
│
├── notebook/
│   ├── CleaningDataset.ipynb
│   └── Model_Training.ipynb
│
├── templates/
│   ├── home.html
│   └── index.html
│
├── application.py
├── requirements.txt
└── README.md
```

## Running the Application

Install dependencies and start the server:

```
pip install -r requirements.txt
python application.py
```


---

## Notes

* The model predicts Fire Weather Index (FWI) based on input features
* Jupyter notebooks are included for data preprocessing and model training
* Saved model files are used directly in the Flask application

---

## Future Improvements

* Improve model performance with advanced algorithms
* Enhance the user interface
* Deploy the application to a cloud platform

---

## Author

Faisal Ahmed Khan
