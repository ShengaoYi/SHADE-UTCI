"""SHADE-UTCI configuration: data locations, model, training and evaluation settings.

Edit the block marked EDIT HERE. Everything below it reproduces the settings of the paper
(eight-city benchmark, seed 2026) and should not be changed if you want to load the
released weights or compare with the published numbers.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# =============================================================================
# EDIT HERE
# =============================================================================
# Centre 512 x 512 SOLWEIG outputs and meteorology (see README, "Data layout").
DATA_ROOT = REPO_ROOT / "data" / "patches512"
# 896 x 896 morphology context (building height, canopy height, terrain, valid mask).
HALO_DATA_ROOT = REPO_ROOT / "data" / "context896"
# Manifest of patch-hours with their split, and training-split normalization statistics.
ACTIVE_MANIFEST_PATH = REPO_ROOT / "data" / "manifest.csv"
STATS_PATH = REPO_ROOT / "data" / "normalization_stats.json"
# Training runs, checkpoints and evaluation reports.
EXPERIMENT_ROOT = REPO_ROOT / "runs" / "shade_utci_seed2026"
# Optional precomputed exact shadow (scripts/precompute_shadow_cache.py). None = the
# model ray-marches the shadow itself (identical values, much slower training).
V7_SHADOW_CACHE_ROOT = None
CUDA_VISIBLE_DEVICES = "0"
NUM_WORKERS = 12
# =============================================================================

CHECKPOINT_DIR = EXPERIMENT_ROOT / "checkpoints"
LOG_CSV = EXPERIMENT_ROOT / "training_log.csv"
HOURLY_LOG_CSV = EXPERIMENT_ROOT / "hourly_metrics.csv"
EPOCH_METRICS_DIR = EXPERIMENT_ROOT / "epoch_metrics"
PREDICTION_OUTPUT_DIR = EXPERIMENT_ROOT / "predictions"

# ---- inputs and targets (order matters; it defines the tensor layout)
MORPHOLOGY_VARIABLES = ["BuildingHeight", "Trees", "DEM"]
MET_VARIABLES = ["Wind", "RH", "Td", "press", "Kdn", "Kdiff", "Kdir", "Wd"]
TARGET_VARIABLES = ["UTCI", "TMRT", "Kdown", "Kup", "Ldown", "Lup", "Tg", "Shadow", "Sstr"]
# Air temperature, relative humidity and 10-m wind speed in physical units, for the UTCI polynomial.
PHYSICS_FORCING_VARIABLES = ["Td", "RH", "Wind"]
ADD_VALID_MASK_CHANNEL = True
PATCH_SIZE = 512
CONTEXT_SIZE = 896
CONTEXT_MARGIN = (CONTEXT_SIZE - PATCH_SIZE) // 2
if CONTEXT_SIZE <= PATCH_SIZE or CONTEXT_SIZE % 16 or (CONTEXT_SIZE - PATCH_SIZE) % 2:
    raise ValueError("CONTEXT_SIZE must exceed PATCH_SIZE, be divisible by 16 and leave an even margin")
SPLIT_MODE = "mixed_city"        # recorded in checkpoints
ACTIVE_TEST_CITY = None

# ---- architecture (Supplementary Table "Detailed architecture and configuration of SHADE-UTCI")
BASE_CHANNELS = 24
SCALAR_HIDDEN_DIM = 128
V7_SHADOW_HISTORY_HOURS = 3      # shadow for hours h, h-1, h-2, h-3
V7_TRUNK_RATIO = 0.25            # SOLWEIG trunk height = 0.25 x canopy height
V7_TREE_TRANSMISSIVITY = 0.03    # SOLWEIG leaf-on vegetation transmissivity
V7B_HEIGHT_ATTENTION = True      # height-aware solar attention (HSA)
SOLAR_GEOMETRY_HIDDEN = 64
SOLAR_ATTENTION_HEADS = 4
SOLAR_ATTENTION_LAYERS = 2
SOLAR_QUERY_RANGES_METRES = (8.0, 24.0, 64.0, 128.0, 192.0)
SOLAR_MAX_RANGE_METRES = 384.0
SOLAR_MAX_LATERAL_METRES = 4.0
SOLAR_RECEIVER_HEIGHT_METRES = 1.1
SSTR_REFERENCE_W_M2 = 400.0
SSTR_LOG_RANGE = 2.0
# UTCI polynomial of SOLWEIG-GPU (GPL-3.0), shipped with this package.
SOLWEIG_UTCI_MODULE = REPO_ROOT / "shade_utci" / "solweig_utci.py"

# ---- losses (Supplementary Table "Loss functions and weighting coefficients")
TARGET_WEIGHTS = {
    "UTCI": 1.0, "TMRT": 0.7,
    "Kdown": 0.15, "Kup": 0.15, "Ldown": 0.15, "Lup": 0.15,
    "Tg": 0.25, "Shadow": 0.10, "Sstr": 0.30,
}
DIRECT_TMRT_AUX_WEIGHT = 0.25
DIRECT_UTCI_HINT_AUX_WEIGHT = 0.10
PHYSICS_SSTR_WEIGHT = 0.10
RADIATION_RANGE_WEIGHT = 0.02
SOLAR_VISIBILITY_LOSS_WEIGHT = 0.03

# ---- training (Supplementary Table "Model training and evaluation configuration")
RANDOM_SEED = 2026
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 8  # effective batch 64
LEARNING_RATE = 2.0e-4
WEIGHT_DECAY = 1.0e-4
EPOCHS = 100                     # cosine schedule length and maximum number of epochs
EARLY_STOPPING_PATIENCE = 10     # epochs without improvement of the thermal validation score
AMP = True
GRADIENT_CLIP_NORM = 1.0
RESUME = True                    # continue from checkpoints/latest.pt (or mid_epoch.pt)
MID_EPOCH_CHECKPOINT_BATCHES = 2000

# ---- evaluation
TREE_HEIGHT_THRESHOLD_M = 2.0    # tree-canopy stratum of the evaluation report
SHADOW_THRESHOLD = 0.5           # sunlit / shaded stratum
