"""All paths and parameters of the project. Change values here, not in other files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
TABLE_DIR = ROOT / "results" / "tables"

# None = Open3D sample (Redwood, RGB-D). Later: RAW_DIR / "lidar.ply"
DATA_PATH = None

SEED = 42

# Test values for the Redwood sample only (unit: meter)
VOXEL_SIZE = 0.02
NORMAL_RADIUS = 0.10
NORMAL_MAX_NN = 30
SOR_NB_NEIGHBORS = 20
SOR_STD_RATIO = 2.0
RANSAC_DISTANCE = 0.02
RANSAC_N = 3
RANSAC_ITERATIONS = 1000
