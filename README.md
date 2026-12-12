# Breast Cancer Diagnosis API

![CI](https://github.com/ajityadav99/breast-cancer-diagnosis-api/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

This project trains a classifier that predicts whether a breast mass is **malignant or benign** from 30 cell-nucleus measurements, and serves it as a **REST API** with FastAPI and Docker. CI runs the tests on every push.

> Educational project on the public Wisconsin Diagnostic Breast Cancer dataset. It is not a medical device.

## Highlights

- **Model selection without leakage:** four candidate pipelines (Logistic Regression, RBF-SVM, Random Forest, Gradient Boosting) are compared with stratified 5-fold cross-validation. Scaling sits inside each pipeline, so it is fitted per fold.
- **Metric that fits the problem:** "malignant" is the positive class. The model is chosen on ROC-AUC, with **recall** (the share of cancers caught) as the tie-breaker, because a missed cancer costs more than a false alarm.
- **Explainability:** permutation importance on the held-out set shows which measurements drive predictions.
- **Production-style serving:** typed request and response schemas, validation of missing or unknown features, a batch endpoint, a health check, and a Docker image that runs as a non-root user.
- **Tested and automated:** pytest suite plus a GitHub Actions workflow that trains, tests and builds the Docker image.

## Results

The model was trained on 455 samples and evaluated on a held-out test set of 114 samples. The exact numbers are in [`reports/metrics.json`](reports/metrics.json).

| Model | CV ROC-AUC | CV recall (malignant) | CV F1 |
|---|---:|---:|---:|
| **logistic regression** | 0.996 ± 0.005 | 0.953 | 0.964 |
| svm rbf | 0.995 ± 0.004 | 0.959 | 0.967 |
| random forest | 0.988 ± 0.007 | 0.935 | 0.946 |
| gradient boosting | 0.991 ± 0.005 | 0.947 | 0.955 |

**Held-out test set (logistic regression):** ROC-AUC **0.996**, accuracy **96.5%**, recall on malignant cases **92.9%**, F1 **0.951**.

| ROC curve | Confusion matrix |
|---|---|
| ![ROC](reports/figures/roc_curve.png) | ![Confusion matrix](reports/figures/confusion_matrix.png) |

![Feature importance](reports/figures/feature_importance.png)

## Quick start

```bash
git clone https://github.com/ajityadav99/breast-cancer-diagnosis-api.git
cd breast-cancer-diagnosis-api
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m src.train          # trains, compares models, saves models/model.joblib
pytest -q                    # runs the API tests
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs** for interactive Swagger docs.

### With Docker

```bash
docker build -t breast-cancer-api .
docker run -p 8000:8000 breast-cancer-api
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check, and whether the model is loaded |
| GET | `/model-info` | Model name, test metrics, the 30 expected feature names |
| POST | `/predict` | One prediction |
| POST | `/predict/batch` | Up to 1,000 predictions |

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d @examples/sample_request.json
```

```json
{"prediction": "malignant", "probability_malignant": 0.99, "threshold": 0.5, "model": "logistic_regression"}
```

## Project structure

```
├── app/main.py              FastAPI service
├── src/train.py             training, model comparison, figures
├── tests/test_api.py        API tests
├── examples/                sample request payload
├── reports/                 metrics.json and figures
├── Dockerfile               self-contained image (trains at build)
└── .github/workflows/ci.yml CI: train, test, docker build
```

## Possible extensions

- Tune the decision threshold against a recall target, such as 98%.
- Add probability calibration and a reliability plot.
- Deploy to Render, Railway or Hugging Face Spaces.

## Dataset

W. N. Street, W. H. Wolberg and O. L. Mangasarian, *Breast Cancer Wisconsin (Diagnostic)*, UCI Machine Learning Repository. The dataset ships with scikit-learn (`load_breast_cancer`), so nothing needs to be downloaded.

## License

MIT
