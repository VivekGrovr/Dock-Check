FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py gbfs.py predict.py features.py ./
COPY templates/ templates/
COPY fixtures/ fixtures/
COPY artifacts/dock_risk.joblib artifacts/dock_risk.joblib

ENV PORT=8080
EXPOSE 8080
# One worker so the in-memory snapshot history (used for the dock trend) is shared by all requests.
CMD exec gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 30 "app:create_app()"
