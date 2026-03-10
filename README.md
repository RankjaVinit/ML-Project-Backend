# CardioPredict Backend API

Flask-based REST API for the CardioPredict cardiovascular disease prediction application.

## Features

- ✅ Optimized Logistic Regression model (73.39% accuracy)
- ✅ Single prediction endpoint
- ✅ Batch prediction support
- ✅ Model information endpoint
- ✅ Feature information endpoint
- ✅ CORS enabled for frontend integration

## Installation

1. **Install dependencies:**

```bash
pip install -r requirements.txt
```

2. **Ensure model files exist:**
   The following files should be in the `../data/` directory:

- `cardio_model_optimized.pkl` - Trained Logistic Regression model
- `scaler_optimized.pkl` - StandardScaler for feature normalization

## Running the API

**Development Mode:**

```bash
python app.py
```

The API will start on `http://localhost:5000`

**Production Mode (using Gunicorn):**

```bash
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

## API Endpoints

### 1. Health Check

```
GET /api/health
```

Returns: `{"status": "ok", "message": "CardioPredict API is running"}`

### 2. Model Information

```
GET /api/model-info
```

Returns model metrics and parameters:

```json
{
  "model": "Logistic Regression",
  "metrics": {
    "accuracy": 0.7339,
    "f1_score": 0.7126,
    "roc_auc": 0.7989,
    "precision": 0.7089,
    "recall": 0.7164
  },
  "parameters": {
    "C": 1.0,
    "random_state": 900,
    "max_iter": 100000,
    "solver": "lbfgs"
  }
}
```

### 3. Single Prediction

```
POST /api/predict
```

**Request Body:**

```json
{
  "age": 50,
  "gender": 0,
  "height": 165,
  "weight": 70,
  "ap_hi": 120,
  "ap_lo": 80,
  "cholesterol": 1,
  "gluc": 1,
  "smoke": 0,
  "alco": 0,
  "active": 1
}
```

**Response:**

```json
{
  "prediction": 0,
  "risk_score": 0.2845,
  "risk_level": "Low",
  "risk_color": "#10b981",
  "probability_no_disease": 0.7155,
  "probability_disease": 0.2845,
  "message": "Low risk of cardiovascular disease"
}
```

**Risk Levels:**

- **Low:** risk_score < 0.3
- **Moderate:** 0.3 <= risk_score < 0.6
- **High:** risk_score >= 0.6

### 4. Batch Prediction

```
POST /api/batch-predict
```

**Request Body:**

```json
[
  {"age": 50, "gender": 0, "height": 165, ...},
  {"age": 45, "gender": 1, "height": 175, ...}
]
```

**Response:**

```json
{
  "predictions": [
    { "prediction": 0, "risk_score": 0.2845, "risk_level": "Low" },
    { "prediction": 1, "risk_score": 0.6234, "risk_level": "High" }
  ]
}
```

### 5. Feature Information

```
GET /api/feature-info
```

Returns detailed information about all features and their expected ranges.

## Feature Details

| Feature     | Type        | Range/Values         | Description                                   |
| ----------- | ----------- | -------------------- | --------------------------------------------- |
| age         | numeric     | 30-65 years          | Patient age                                   |
| gender      | categorical | 0 (Female), 1 (Male) | Patient gender                                |
| height      | numeric     | 140-210 cm           | Patient height                                |
| weight      | numeric     | 40-150 kg            | Patient weight                                |
| ap_hi       | numeric     | 90-200 mmHg          | Systolic blood pressure                       |
| ap_lo       | numeric     | 50-110 mmHg          | Diastolic blood pressure                      |
| cholesterol | categorical | 0, 1, 2              | 0=Normal, 1=Above Normal, 2=Well Above Normal |
| gluc        | categorical | 0, 1, 2              | 0=Normal, 1=Above Normal, 2=Well Above Normal |
| smoke       | binary      | 0, 1                 | 0=No, 1=Yes                                   |
| alco        | binary      | 0, 1                 | 0=No, 1=Yes                                   |
| active      | binary      | 0, 1                 | 0=Not Active, 1=Active                        |

## Error Handling

All endpoints return appropriate HTTP status codes:

- **200:** Successful request
- **400:** Bad request (invalid data)
- **404:** Endpoint not found
- **500:** Server error

Error responses include a message:

```json
{
  "error": "Description of the error"
}
```

## Environment Variables

Configure via `.env` file:

```
FLASK_ENV=development
FLASK_APP=app.py
DEBUG=True
HOST=0.0.0.0
PORT=5000
```

## Integration with Frontend

The frontend should use the API at:

```
http://localhost:5000/api
```

Configure in your frontend `.env`:

```
VITE_CARDIO_API=http://localhost:5000/api
```

## Notes

- The model was hyperparameter-tuned using GridSearchCV and RandomizedSearchCV
- Features are scaled using StandardScaler before prediction
- The model was trained on 68,177 patient records from the Cardiovascular Disease dataset
- All predictions should be reviewed by a healthcare professional - this is not a medical diagnosis tool

## License

© 2026 CardioPredict AI
