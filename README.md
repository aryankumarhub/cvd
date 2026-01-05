CVD Risk Prediction using Machine Learning

This project implements a machine learning pipeline to predict Cardiovascular Disease (CVD) risk using the NHANES dataset. The workflow includes data preprocessing, exploratory data analysis (EDA), model training with stacking ensemble, threshold tuning for F1 score, and a simple Flask web app for user interaction.

Project Overview

Dataset: NHANES (National Health and Nutrition Examination Survey)

Objective: Predict risk of cardiovascular disease using clinical and demographic features

Model: Stacking Classifier (LightGBM + XGBoost + Random Forest with Logistic Regression as meta-learner)

Threshold Tuning: Chosen using F1 score on validation set

Deployment: Flask API with a simple HTML form for predictions on localhost

Features Used

Age, Sex, Race, PIR

BMI, Waist Circumference

Glucose, HDL, Total Cholesterol, HSCRP, Insulin

Hemoglobin, Hematocrit, WBC, Platelets, MCV, RDW

Project Structure 
CVD-Disease-Prediction/
│
├── app.py                     # Flask API for deployment
├── cvd.py             # Main training + evaluation script
├── cvd_model.joblib           # Trained model with tuned threshold
├── cleaned_dataset.csv        # Preprocessed dataset used for training
├── requirements.txt           # Required Python packages
├── README.md                  # Project documentation
│
├── templates/
│   └── index.html    


Workflow

Data Preparation

Load and clean NHANES data

Merge multiple CSV files into a single dataset

Handle missing values and imbalanced classes

Exploratory Data Analysis (EDA)

Class distribution visualization

Missing value analysis

Correlation matrix and feature statistics

Model Training

Train LightGBM, XGBoost, Random Forest base learners

Combine models using Stacking Classifier

Address imbalance with class weights and scale_pos_weight

Threshold Tuning

Tune decision threshold using F1 score on validation set

Option to switch to specificity-based threshold (e.g., 90%)

Evaluation

Metrics: AUROC, AUPRC, F1-score, Precision, Recall

Separate train, validation, and test evaluations

Deployment (Flask)

Train model using train_model.py

Serve predictions on http://127.0.0.1:5000

Accept user input via a simple web form or JSON POST requests

How to Run

Install required packages:

pip install -r requirements.txt


Train the model:

python cvd.py


Start the Flask server:

python app.py


Open in browser:

http://127.0.0.1:5000

Outputs

cvd_model.joblib → trained model with threshold

Flask app → localhost GUI and API for predictions

EDA plots → class distribution, missing values, correlation matrix

Notes

For local deployment only (development server)

Threshold tuning can be adjusted to balance recall and precision depending on use case

Extendable to production with a proper WSGI server
