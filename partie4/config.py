
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Données
DATASET_PATH = PROJECT_DIR / "data/chanel_dataset_part2.csv"

# Modèles
IMAGE_MODEL_PATH = PROJECT_DIR / "models/MobileNetV2_Chanel_Final.keras"
TEXT_MODEL_PATH = PROJECT_DIR / "models/Word2Vec.model"

# Embeddings
EMBEDDINGS_DIR = PROJECT_DIR / "embeddings"

TEXT_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "text_embeddings.npy"
IMAGE_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "image_embeddings.npy"
IMAGE_INDICES_PATH = EMBEDDINGS_DIR / "image_indices.csv"

# Paramètres
MIN_PRODUCTS_PER_CATEGORY = 20
DEFAULT_TOP_N = 5
