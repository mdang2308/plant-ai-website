from pathlib import Path
import torch

# Cấu trúc:
# AI_PLANT_DOCTOR/
# ├── AI_PLANT_DOCTOR_PACKAGE/
# └── backend/
#     └── app/

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent
PACKAGE_DIR = PROJECT_DIR / "AI_PLANT_DOCTOR_PACKAGE"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Fusion đã xác nhận
IMAGE_WEIGHT = 0.55
TEXT_WEIGHT = 0.45

# Disease
DISEASE_RESNET = (
    PACKAGE_DIR / "models/disease/resnet50/resnet50_best_val_acc.pth"
)
DISEASE_CLIP_CACHE = (
    PACKAGE_DIR / "models/disease/clip/frozen_clip_cache_seed_42.pt"
)
DISEASE_ADAPTER = (
    PACKAGE_DIR / "models/disease/clip/linear_adapter_seed_42.pt"
)
DISEASE_KB = (
    PACKAGE_DIR / "models/disease/knowledge_base/thongke.xlsx"
)

# Pest
PEST_RESNET = (
    PACKAGE_DIR / "models/pest/resnet50/best_resnet50_ip102.pth"
)
PEST_CLIP_ADAPTER = (
    PACKAGE_DIR / "models/pest/clip/KB2_C3_LinearAdapter_Best.pt"
)
PEST_CLIP_EMBEDDINGS = (
    PACKAGE_DIR / "models/pest/clip/KB2_C3/record_embeddings.pt"
)
PEST_CLIP_METADATA = (
    PACKAGE_DIR / "models/pest/clip/KB2_C3/encoded_description_metadata.csv"
)
PEST_E5_EMBEDDINGS = (
    PACKAGE_DIR / "models/pest/e5/KB2_C3/record_embeddings.pt"
)
PEST_E5_METADATA = (
    PACKAGE_DIR / "models/pest/e5/KB2_C3/encoded_description_metadata.csv"
)
PEST_MAPPING = (
    PACKAGE_DIR / "models/pest/mapping/IP102_Class_Mapping.csv"
)
PEST_KB = (
    PACKAGE_DIR / "models/pest/knowledge_base/IP102.xlsx"
)

E5_MODEL_NAME = "intfloat/multilingual-e5-base"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch16"

NUM_DISEASE_CLASSES = 40
NUM_PEST_CLASSES = 102