# Insurance Risk Prediction Backend

This repository contains the backend service for the **Insurance Risk Prediction System**, built using **FastAPI**.  
It exposes a REST API that serves predictions from two trained machine learning models:

- Logistic Regression
- Decision Tree

The models were trained offline, exported using `joblib`, and integrated into this backend for inference.

---

## 🚀 Features

- FastAPI-based REST API
- Predicts insurance risk using:
  - Logistic Regression
  - Decision Tree
- Accepts structured JSON input
- Returns model predictions and probability scores
- CORS enabled for frontend integration
- Ready for cloud deployment (Render)

---

## 🧠 Machine Learning Models

The following models are used:
- **Logistic Regression** (with probability output)
- **Decision Tree Classifier**

Models were trained in a separate notebook and exported using `joblib`.



