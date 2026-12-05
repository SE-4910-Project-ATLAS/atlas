FROM python:3.15.2-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
# Message schemas from contracts/ (build context "contracts" in compose.yaml), used to
# validate the messages of the vision service (S4PT-62).
COPY --from=contracts schemas ./contracts/schemas
ENV SCHEMA_DIR=/app/contracts/schemas

RUN useradd --create-home atlas
USER atlas

EXPOSE 8000
# Apply the database migrations (app/migrations), then start the API.
CMD ["sh", "-c", "python -m app.db && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
