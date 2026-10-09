import os
import torch

SEED = 4242
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SAVE_DIR = "./assets"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

FIGURE_DIR = os.path.join(MODEL_SAVE_DIR, "figures")
os.makedirs(FIGURE_DIR, exist_ok=True)

RUN_OUTPUT_DIR = os.path.join(MODEL_SAVE_DIR, "runs")
os.makedirs(RUN_OUTPUT_DIR, exist_ok=True)

CACHE_DIR = "embeddings_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

METRICS_LOG_PATH = os.path.join(RUN_OUTPUT_DIR, "metrics_log.csv")
RUN_SUMMARY_PATH = os.path.join(RUN_OUTPUT_DIR, "run_summary.json")

# Dataset Paths
POSITIVE_CSV = "./datasets/dbp_bench_matched/dbp_bench_matched_train_positive.csv"
NEGATIVE_CSV = "./datasets/dbp_bench_matched/dbp_bench_matched_train_negative.csv"
TEST_POSITIVE_CSV = "./datasets/dbp_bench_matched/dbp_bench_matched_test_positive.csv"
TEST_NEGATIVE_CSV = "./datasets/dbp_bench_matched/dbp_bench_matched_test_negative.csv"

# Training Parameters
WAVELET_TYPE = "shannon"
HIDDEN_DIMS = (512, 256, 128, 64)

BEST_T = 1.0
BEST_LAMBDA = 0.75
K_GENERATIONS = 2
TEACHER_EPOCHS = 12
SELF_DISTILL_EPOCHS = 30

LEARNING_RATE = 1e-4
BATCH_SIZE = 32
WEIGHT_DECAY = 0.0
N_FOLDS = 5
CV_MAX_EPOCHS = 50

# Embedding Models
PROTT5_MODEL = "Rostlab/prot_t5_xl_uniref50"
ESM2_MODEL = "facebook/esm2_t33_650M_UR50D"

PROTREK_CONFIG = {
    "protein_config": "ProTrek/weights/ProTrek_650M/esm2_t33_650M_UR50D",
    "text_config": "ProTrek/weights/ProTrek_650M/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    "structure_config": "ProTrek/weights/ProTrek_650M/foldseek_t30_150M",
    "from_checkpoint": "ProTrek/weights/ProTrek_650M/ProTrek_650M.pt",
}

# Embedding Dimensions
PROTT5_DIM = 1024
PROTREK_DIM = 1024
ESM2_DIM = 1280
ESM2_MAX_LEN = 3000

MODALITY_NAMES = ["ProtT5", "ProTrek-Seq", "ESM2"]
