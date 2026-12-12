# Bank Customer Churn Predictor
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bankcustomerchurnclassification.streamlit.app/)

This project contains a Machine Learning application to predict bank customer churn. It uses:
- **FastAPI** as the backend API serving the ML model.
- **Streamlit** as the frontend web interface.
- **Docker** and **Docker Compose** to containerize and run the entire application.

## Live Demo 
You can try the deployed web application directly on Streamlit Community Cloud:

- **Live App:** [https://bankcustomerchurnclassification.streamlit.app/](https://bankcustomerchurnclassification.streamlit.app/)


## Prerequisites
- Docker and Docker Compose installed on your system.

## How to run locally

1. Clone this repository (or navigate to this directory).
2. Open a terminal and run:
   ```bash
   docker-compose up --build
   ```
3. Wait for the images to build and start.
4. Access the web interface by opening your browser to:
   [http://localhost:8501](http://localhost:8501)
5. Access the FastAPI backend documentation (Swagger UI) at:
   [http://localhost:8000/docs](http://localhost:8000/docs)

## Project Structure
- `streamlit_app.py`: Standalone Streamlit entry point used for Streamlit Community Cloud deployment.
- `model/`: Contains the script to train and export the model (`train.py`) and the exported model (`churn_model.joblib`).
- `backend/`: FastAPI application code and `Dockerfile`.
- `frontend/`: Streamlit application code and `Dockerfile`.
- `docker-compose.yml`: Docker composition file linking the frontend and backend.
