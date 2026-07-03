# 🏡 House Price Predictor: End-to-End ML Microservice

A full-stack, decoupled Machine Learning application that predicts continuous real estate prices based on the Kaggle House Prices dataset. 

This project demonstrates a production-ready system architecture, moving a Scikit-Learn mathematical pipeline out of a local notebook and deploying it as a globally accessible REST API with a dedicated client interface.

## 🚀 Live Production Links
* **Frontend UI (Vercel):** [Insert your Vercel URL here]
* **Backend API (Render):** [Insert your Render URL here]/stats

## ⚙️ System Architecture 
The application utilizes a **Decoupled Microservice Architecture** managed within a Monorepo:

1. **Client-Side (Frontend):** A lightweight, static web interface built with Vanilla JavaScript and Tailwind CSS. It captures user inputs and handles asynchronous HTTP network requests to the cloud backend.
2. **Server-Side (Backend):** A high-performance FastAPI Python server. It manages cross-origin resource sharing (CORS), intercepts JSON payloads, maps user inputs to a 79-column data matrix, and serves the serialized model.
3. **The ML Pipeline:** A mathematically optimized Scikit-Learn `Pipeline` utilizing a `ColumnTransformer` for robust data imputation and one-hot encoding, powered by an L2-Regularized **Ridge Regression** model to prevent high-dimensionality overfitting.

## 🧰 Tech Stack
* **Machine Learning:** `scikit-learn`, `pandas`, `numpy`, `joblib`
* **Backend API:** Python 3, `FastAPI`, `uvicorn`, `pydantic`
* **Frontend UI:** HTML5, Vanilla JavaScript, Tailwind CSS (CDN)
* **Cloud Infrastructure:** Vercel (Static Hosting), Render (Web Service API)

## 📂 Monorepo Structure
```text
house-price-predictor/
│
├── backend/
│   ├── main.py                   # FastAPI server and endpoint routing
│   ├── house_price_model.pkl     # Serialized Ridge Regression Pipeline
│   └── requirements.txt          # Production Python dependencies
│
└── frontend/
    └── index.html                # Tailwind UI and API fetch logic
