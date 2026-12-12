FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY common.py train.py app.py ./
COPY data/features.json data/all_servers.csv ./data/
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
