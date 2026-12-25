FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY docqa docqa
COPY sample_docs sample_docs
EXPOSE 8000
CMD ["uvicorn", "docqa.api:app", "--host", "0.0.0.0", "--port", "8000"]
