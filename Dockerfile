FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY bot.py compose_submission.py submission.jsonl README.md ./
COPY vera ./vera
COPY dataset ./dataset
COPY judge_simulator.py ./

EXPOSE 8080

CMD ["sh", "-c", "uvicorn vera.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
