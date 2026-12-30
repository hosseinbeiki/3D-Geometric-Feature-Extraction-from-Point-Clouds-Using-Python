"""All settings of the project. Change values here, not inside the other files.

Lengths written "x s" are multiples of s = median nearest-neighbor distance of the raw cloud.
"""
INPUT_FILE = None          # None = Open3D sample "PLYPointCloud"; or e.g. r"data/my_cloud.ply"
RESULTS_DIR = "results"

VOXELS = [1.5, 2, 3, 5, 8]             # x s
SOR_NB = 20
SOR_STDS = [1.0, 2.0, 3.0]
THRESHOLDS = [1, 2, 3, 5, 8]           # x s
RANSAC_ITER = 1000
SEEDS = list(range(10))
NORMAL_RADII = [12, 20, 32]            # x s
FEATURE_RADII = [12, 20, 32]           # x s
MAX_NN = 100
MIN_NN = 20                            # minimum neighbors for normal estimation
ANGLE_THRESHOLD = 10.0                 # deg, max angle between point normal and plane normal

# Fixed values used when ONE parameter is studied and the others must stay constant
BASE_VOXEL, BASE_STD, BASE_THR = 3, 2.0, 3
BASE_NORMAL, BASE_FEATURE = 20, 20

# Acceptance limits: agree on them in the group BEFORE looking at the results.
# They assume the cloud is in meters.
MAX_P95_ERROR = 0.010      # m, voxel geometric error (95th percentile)
MAX_SPREAD_DEG = 1.0       # deg, variation of the plane normal over the seeds
MAX_ANGLE_DEG = 2.0        # deg, mean angle to the reference plane
MAX_OFFSET = 0.005         # m, plane shift at a fixed reference point
TOP_N = 5

# Camera used for every image (same view = fair comparison)
VIEW_FRONT = [0.43, -0.21, -0.88]
VIEW_UP = [-0.07, -0.98, 0.20]
