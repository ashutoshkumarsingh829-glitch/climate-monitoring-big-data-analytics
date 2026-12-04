from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PREDICTION_DATA_DIR = DATA_DIR / "predictions"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "rainfall_estimator_nasa_power.joblib"
MODEL_METRICS_PATH = PREDICTION_DATA_DIR / "model_metrics_nasa_power.json"

HDFS_NAMENODE_URL = os.getenv("HDFS_NAMENODE_URL", "http://localhost:9870")
HDFS_WEBHDFS_URL = os.getenv("HDFS_WEBHDFS_URL", "http://localhost:9870/webhdfs/v1")
HDFS_USER = os.getenv("HDFS_USER", "hadoop")
HDFS_NAMENODE_RPC_URL = os.getenv(
    "HDFS_NAMENODE_RPC_URL",
    "hdfs://localhost:8020",
)

SUPPORTED_CITIES = (
    "Bengaluru",
    "Delhi",
    "Mumbai",
    "Chennai",
    "Kolkata",
    "Hyderabad",
)

NASA_POWER_API_URL = os.getenv(
    "NASA_POWER_API_URL",
    "https://power.larc.nasa.gov/api/temporal/daily/point",
)
