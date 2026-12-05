# Heart Disease Prediction

This repository contains a machine learning project that predicts the likelihood of heart disease using the UCI Heart Disease dataset. The project includes a Jupyter notebook with comprehensive analysis and a Streamlit web application for interactive predictions using three classifiers: Logistic Regression, Decision Tree, and Random Forest.

## Project Overview

- **Objective:** Develop a binary classification model to predict heart disease risk based on patient data.
- **Dataset:** UCI Heart Disease dataset (920 records), preprocessed to handle missing values and outliers, retaining 904 records for modeling.
- **Model:** Random Forest performing best, achieving 88.96% accuracy and 90.43% F1-score.
- **Tools:** Python, pandas, scikit-learn, Seaborn, Matplotlib, Streamlit.

## Features

- **Data Preprocessing:** Null-value imputation (median/mode), outlier handling (IQR), one-hot encoding, and feature scaling.
- **Model Training:** Logistic Regression, Decision Tree, and Random Forest are compared; the web app uses Random Forest for final predictions.
- **Visualization:** Exploratory data analysis with histograms, correlation heatmaps, and feature-importance plots.
- **Web Application:** Interactive Streamlit app for real-time heart disease risk prediction with user-input sliders and selectboxes.

## Live Demo

Check out the deployed Streamlit app [here](https://heart-disease-cq5pyufpjgnklxhgsjt3n8.streamlit.app/).

## Notebook and Analysis

The companion notebook, `HeartDiseasePrediction.ipynb`, documents the analysis workflow and model experiments.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Disclaimer

This project is for educational purposes only and must not be used as a substitute for professional medical advice, diagnosis, or treatment.
