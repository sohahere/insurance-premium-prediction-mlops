FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt pyproject.toml setup.py ./
COPY src ./src
COPY app.py ./
COPY config ./config
COPY saved_models ./saved_models

RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]