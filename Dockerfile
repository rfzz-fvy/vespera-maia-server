FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN curl -L "https://github.com/rfzz-fvy/vespera-maia-server/releases/download/1.0/maia3-23m.fp16.onnx" -o /app/maia3-23m.fp16.onnx

COPY app.py .

EXPOSE 19000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "19000"]
