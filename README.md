# NYC Taxi MLOps — End-to-End Pipeline
**MLOps Maturity Level 2 | FastAPI Inference Website | Drift Detection**

![Dashboard](screenshots/dashboard_predict.svg)

---
## 🎬 Video Walkthrough
 
[![Video Walkthrough](https://img.shields.io/badge/YouTube-Video%20Walkthrough-red?style=for-the-badge&logo=youtube)](https://youtu.be/sB06e-Q1W9Y)
 
▶️ **[Click here to watch the full code + system demo walkthrough](https://youtu.be/sB06e-Q1W9Y)**
 
The video covers:
- Code walkthrough — `train_model.py`, `app.py`, `drift_detection.py`
- Live inference website demo
- Drift detection in action
- MLflow experiment tracking


## What This Project Does

End-to-end MLOps pipeline using the **NYC Yellow Taxi Trip dataset** to predict fare amounts.  
Demonstrates MLOps Maturity Level 2 with automated training, model versioning, live inference website, and statistical drift detection.

| Component | Technology |
|---|---|
| Dataset | NYC TLC Yellow Taxi Trip Records (2016) |
| Model | Gradient Boosting Regressor (scikit-learn) |
| Experiment Tracking | MLflow |
| Inference API | FastAPI + Pydantic |
| Web Dashboard | HTML/CSS/JS (4-tab UI) |
| Drift Detection | KS-Test + PSI |
| Deployment | Docker + Docker Compose |

---

## MLOps Level 2 Checklist

| Requirement | Status | File |
|---|---|---|
| Automated training pipeline | ✅ | `train_model.py` |
| Feature engineering (10 features) | ✅ | `train_model.py` |
| Experiment tracking (MLflow) | ✅ | auto-saved to `mlruns/` |
| Versioned model artifact | ✅ | `model.pkl` + `model_metadata.json` |
| REST API for inference | ✅ | `app.py` |
| Input validation | ✅ | `app.py` (Pydantic schemas) |
| Prediction logging / audit trail | ✅ | `data/prediction_log.jsonl` |
| Web UI for inference | ✅ | `templates/index.html` |
| Data drift detection | ✅ | `drift_detection.py` |
| Target drift detection | ✅ | `drift_detection.py` |
| Drift report | ✅ | `drift_report.json` |
| Containerized deployment | ✅ | `Dockerfile` + `docker-compose.yml` |


---

## File Structure

```
README.md               <- You are here
train_model.py          <- Data loading, feature engineering, training, MLflow logging
app.py                  <- FastAPI inference server (REST API + web dashboard)
drift_detection.py      <- KS-test + PSI drift detection
requirements.txt        <- Python dependencies
Dockerfile              <- Container build
docker-compose.yml      <- Multi-service: API + MLflow UI
model.pkl               <- Trained model (StandardScaler + GBM pipeline)
model_metadata.json     <- Model version, run ID, metrics
drift_report.json       <- Latest drift analysis output
data_sample.csv         <- Sample of training data (500 rows)
templates/
  index.html            <- Full web dashboard (Fare Predictor + Drift Monitor)
screenshots/
  dashboard_predict.svg <- Dashboard screenshot
  drift_monitor.svg     <- Drift monitor screenshot
```

---

## Dataset

**NYC Yellow Taxi Trip Records** — NYC Taxi & Limousine Commission (TLC), January 2016.

Download the real dataset:
```bash
wget https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2016-01.parquet \
     -O data/yellow_tripdata_2016-01.parquet
```

If not present, the pipeline uses realistic synthetic data with identical schema automatically.

**Source:** https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

---

## How to Run

### Local Python

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Download real TLC data — see Dataset section above

# 3. Train the model
python train_model.py

# 4. Run drift detection
python drift_detection.py

# 5. Start the inference website
uvicorn app:app --reload --port 8000

# 6. Open in browser
open http://localhost:8000

# 7. View MLflow experiment tracking
mlflow ui --port 5000
```

### Docker (one command)

```bash
docker-compose up --build
# Dashboard + API:  http://localhost:8000
# MLflow UI:        http://localhost:5000
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web dashboard |
| GET | `/health` | Model health + metrics |
| POST | `/predict` | Predict taxi fare |
| GET | `/predictions/recent` | Prediction log |
| POST | `/drift/check` | Run drift analysis |
| GET | `/drift/report` | Latest drift report |

### Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "pickup_hour": 8,
    "pickup_dow": 1,
    "trip_distance": 3.5,
    "passenger_count": 2,
    "pickup_latitude": 40.7580,
    "pickup_longitude": -73.9855,
    "dropoff_latitude": 40.6892,
    "dropoff_longitude": -74.0445
  }'
```

Response:
```json
{
  "predicted_fare": 14.82,
  "confidence_low": 12.60,
  "confidence_high": 17.04,
  "model_version": "a847b053",
  "predicted_at": "2024-01-15T08:23:41"
}
```

---

## Drift Detection

![Drift Monitor](screenshots/drift_monitor.svg)

Compares training (reference) vs live prediction distributions using:

| Method | Threshold | Action |
|---|---|---|
| KS-Test p-value | < 0.05 | Distributions differ significantly |
| PSI < 0.10 | Stable | No action needed |
| PSI 0.10–0.20 | Warning | Monitor closely |
| PSI > 0.20 | **Drift** | **Retrain model** |

```bash
python drift_detection.py
# Output saved to: drift_report.json
```

---

## Model Performance

| Metric | Value |
|---|---|
| MAE | $0.91 |
| RMSE | $1.14 |
| R² Score | 0.946 |
| Training rows | 100,000 |
| Algorithm | Gradient Boosting Regressor |

---

*MLOps End-to-End Assignment | NYC TLC Yellow Taxi Dataset | MLOps Maturity Level 2*
