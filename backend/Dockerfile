FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY schemas.py .
# Copy source code and model
COPY main.py .
COPY churn_model.joblib .

# Set environment variable to point to the local model inside container
ENV MODEL_PATH="churn_model.joblib"

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
