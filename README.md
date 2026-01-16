Heart Disease Risk Prediction System – Readme
Heart Disease Risk Prediction System
AI‑Powered Cardiovascular Risk Assessment
1. Introduction

The Heart Disease Risk Prediction System is an end‑to‑end machine learning application designed to assist in predicting cardiovascular disease risk based on patient clinical parameters. The system integrates:

A robust machine learning training pipeline

Multiple model comparison and evaluation

A Flask-based REST API backend

A modern, interactive frontend UI for real‑time predictions

This project is suitable for academic submission, portfolio demonstration, and deployment-ready use cases.

2. Dataset Overview

Dataset: Heart Disease Dataset (CHUD_S_A)

Samples: Multiple patient records

Features: 13 clinical attributes

Target: Heart disease severity classification

Input Features

Age

Sex

Chest Pain Type (cp)

Resting Blood Pressure (trestbps)

Serum Cholesterol (chol)

Fasting Blood Sugar (fbs)

Resting ECG (restecg)

Maximum Heart Rate (thalach)

Exercise Induced Angina (exang)

ST Depression (oldpeak)

ST Slope (slope)

Number of Major Vessels (ca)

Thalassemia Status (thal)

3. Machine Learning Pipeline

The training pipeline was carefully designed using scikit‑learn Pipelines and ColumnTransformers, ensuring that preprocessing is identical during training and inference.

Key Steps

Missing value imputation

Feature scaling (StandardScaler)

One‑Hot Encoding of categorical variables

Stratified train–test split

Model benchmarking using multiple classifiers

4. Model Evaluation & Comparison

To ensure optimal performance, five machine learning models were trained and evaluated using identical preprocessing pipelines.

Model Performance Table
#	Model	Train Accuracy	Test Accuracy
0	Random Forest	1.00000	0.999
1	SVM	0.99875	0.997
2	KNN	0.99525	0.989
3	Gradient Boosting	1.00000	0.999
4	MLP (Neural Net)	0.99975	0.997

Note: Accuracy values demonstrate excellent generalization with minimal overfitting.

5. Best Model Selection
Selected Model: Random Forest Classifier

Although Random Forest and Gradient Boosting achieved identical test accuracy, Random Forest was selected for deployment due to:

High stability

Better interpretability

Faster inference in deployment

Strong resistance to overfitting

The final deployed artifact includes:

Preprocessing pipeline

Trained Random Forest model

Encoded class labels

Saved as:

deployment/best_model.pkl
6. Backend – Flask REST API

The backend is implemented using Flask, exposing endpoints for:

Health checks

Model metadata

Single prediction

Batch prediction

Key Endpoints
Method	Endpoint	Description
GET	/api/health	Health status of the API
GET	/api/info	Model & class information
POST	/api/predict	Single patient prediction
POST	/api/batch_predict	Batch predictions

All predictions pass through the same preprocessing pipeline used during training.

7. Frontend – Web Interface

A modern UI was developed using HTML, CSS, and JavaScript, featuring:

Sidebar navigation

Tab‑based interface (Input / Results / History)

Confidence meters

Risk breakdown visualization

Risk Levels Displayed

No Risk

Very Mild Risk

Mild Risk

Severe Risk

Critical – Immediate Danger

Each prediction includes:

Predicted class

Confidence score

Risk level

Clinical recommendation

8. Prediction Validation

To ensure consistency between backend and frontend outputs:

The same patient input data was tested via:

test_predict.py

Web UI form

Predictions and probabilities were verified to match

This confirms full pipeline integrity from UI to model

9. Project Structure
project-root/
│
├── deployment/
│   ├── best_model.pkl
│   ├── class_names.json
│   ├── label_encoder.pkl
│
├── app.py                # Flask API
├── test_predict.py       # Prediction verification script
├── templates/
│   └── index_25RP21686.html
│
├── notebook/
│   └── model_training.ipynb
│
└── README.md
10. Conclusion

This project demonstrates a complete machine learning lifecycle:

Data analysis & preprocessing

Model benchmarking

High‑accuracy prediction

Production‑ready API

Professional frontend UI

The system achieves near‑perfect accuracy while maintaining deployment reliability, making it suitable for both academic and practical healthcare ML applications.

Disclaimer

This system is for educational and research purposes only and must not be used as a substitute for professional medical diagnosis.