FROM python:3.13-slim
WORKDIR /book

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data data
COPY app/__init__.py app/build_cache.py app/page_labels.py app/navigation.py app/ingest.py app/search.py app/
RUN python -m app.ingest && python -m app.search

COPY app app
COPY tests tests
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
