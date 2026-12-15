FROM python:3.13-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag_bot rag_bot
COPY knowledge_base knowledge_base
CMD ["uvicorn", "rag_bot.api:app", "--host", "0.0.0.0", "--port", "8000"]
