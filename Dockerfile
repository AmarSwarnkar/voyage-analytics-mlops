FROM python:3.11-slim
WORKDIR /opt/voyage
COPY requirements.txt pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY dataset ./dataset
ENV PYTHONUNBUFFERED=1
EXPOSE 5000 8501
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "voyage.api:app"]
