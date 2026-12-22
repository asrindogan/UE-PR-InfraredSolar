FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .

# Install application dependencies and CPU-only PyTorch packages
RUN pip install --no-cache-dir -r requirements.txt \
  && pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

COPY main.py .
ENV PYTHONUNBUFFERED=1

# Start the FastAPI application with Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
