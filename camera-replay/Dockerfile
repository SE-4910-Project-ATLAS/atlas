FROM python:3.15.2-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# /clips is mounted read-only from the host; /logs is a volume that the service writes to.
RUN useradd --create-home atlas && mkdir /clips /logs && chown atlas /logs
USER atlas

ENV REPLAY_CLIPS_DIR=/clips

EXPOSE 8002
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
