# Sentiment Analysis MLOps Pipeline

Production-oriented three-class (Positive / Negative / Neutral) sentiment analysis with DistilBERT, MLflow, FastAPI, Streamlit, Docker, and AWS deployment assets.

```mermaid
flowchart LR
  D[TweetEval dataset] --> T[Train: DistilBERT]
  T --> M[MLflow Tracking & Registry]
  M --> A[FastAPI inference]
  U[Streamlit UI] --> A
```

## Quick start

```bash
cp .env.example .env
docker compose up --build
```

Open Streamlit at `http://localhost:8501`, API docs at `http://localhost:8000/docs`, and MLflow at `http://localhost:5000`. The stack is immediately available using a conservative lexical fallback until a registered model exists. Train and register DistilBERT with:

```bash
docker compose exec api python -m pipeline.train_pipeline
```

The pipeline downloads the public Hugging Face `tweet_eval` sentiment dataset (negative/neutral/positive), validates it, fine-tunes DistilBERT, evaluates it, logs runs/artifacts, and registers a model only if it beats the registered production candidate by macro F1.

## Local development

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
streamlit run streamlit_app.py
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0
```

Set `MLFLOW_TRACKING_URI=http://localhost:5000` for training and serving. Configure `MODEL_URI=models:/sentiment-distilbert/Production` after training, or leave it at the default; the service attempts the registry first.

## API

`POST /predict`

```json
{"text":"I really enjoyed this movie."}
```

```json
{"sentiment":"Positive","confidence":0.98}
```

`GET /` and `GET /health` provide readiness information. `/docs` is the interactive OpenAPI UI.

## Repository layout

```text
app/                 FastAPI API, schemas, service and utilities
src/                 reusable ingestion, preprocessing, training/evaluation modules
pipeline/            orchestrated training entry point
configs/             YAML configuration
artifacts/           generated data, model reports and confusion matrices
mlruns/              local MLflow artifacts (Docker volume)
deploy/              EC2 bootstrap and Nginx configuration
.github/workflows/   CI
```

## AWS EC2 Ubuntu deployment

1. Launch Ubuntu 22.04+ EC2 and allow inbound TCP **22** (your IP), **80**, **443**, **8501**, **8000**, and **5000** as appropriate. For a public deployment, prefer exposing only 80/443 and keep the app ports private.
2. SSH to the instance, clone the repository, and run:

```bash
chmod +x deploy/ec2-bootstrap.sh
./deploy/ec2-bootstrap.sh
git clone <your-repository-url> sentiment-analysis-mlops
cd sentiment-analysis-mlops
cp .env.example .env
docker compose up -d --build
```

3. Create DNS records for `api.example.com`, `app.example.com`, and `mlflow.example.com`; update `deploy/nginx.conf` and put it in `/etc/nginx/sites-available/sentiment` (or run Nginx as a host service). Run `sudo nginx -t && sudo systemctl reload nginx`.
4. Optional TLS: `sudo apt install certbot python3-certbot-nginx` then `sudo certbot --nginx -d api.example.com -d app.example.com -d mlflow.example.com`.

Docker services use `restart: unless-stopped`, so they return after host reboots. For durable production MLflow, replace the SQLite/file store in `docker-compose.yml` with PostgreSQL and S3-compatible artifact storage.

## CI/CD

GitHub Actions lints, tests, and builds the API image on every push and pull request. Set `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` repository secrets and uncomment/enable the publish step when image publishing is desired.

## Technology

Python, Hugging Face Transformers/Datasets, DistilBERT, PyTorch, scikit-learn, MLflow, FastAPI, Streamlit, Docker Compose, AWS EC2, Nginx and GitHub Actions.
