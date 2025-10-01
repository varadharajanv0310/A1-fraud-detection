import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg://fraud:fraud@localhost:5435/fraud"
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6380/0")
PORT = int(os.getenv("PORT", "8001"))

DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", "500"))
DRIFT_PSI_THRESHOLD = float(os.getenv("DRIFT_PSI_THRESHOLD", "0.2"))
RETRAIN_COOLDOWN_S = int(os.getenv("RETRAIN_COOLDOWN_S", "15"))

MODEL_STORE = os.getenv("MODEL_STORE", "models_store")

# The model's input features (order matters for the ONNX signature).
FEATURES = [
    "amount",
    "amount_zscore",
    "txn_count_1h",
    "avg_amount_24h",
    "hour",
    "is_foreign",
    "merchant_risk",
    "card_age_days",
]
