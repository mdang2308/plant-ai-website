
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from transformers import CLIPModel, CLIPProcessor


# ============================================================
# LINEAR ADAPTER
# ============================================================

class LinearAdapter(nn.Module):
    def __init__(self, dimension=512):
        super().__init__()
        self.linear = nn.Linear(dimension, dimension, bias=True)

    def forward(self, x):
        return F.normalize(self.linear(x), dim=-1)


# ============================================================
# CLIP RETRIEVAL
# ============================================================

class CLIPRetrieval:

    def __init__(
        self,
        cache_path,
        adapter_path,
        branch="disease",
        model_name="openai/clip-vit-base-patch16",
        device=None
    ):
        self.branch = branch
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # ----------------------------------------------------
        # LOAD CLIP
        # ----------------------------------------------------

        print(f"[CLIP-{branch}] Loading CLIP...")

        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        # ----------------------------------------------------
        # LOAD LINEAR ADAPTER
        # ----------------------------------------------------

        print(f"[CLIP-{branch}] Loading adapter...")

        adapter_checkpoint = torch.load(
            adapter_path,
            map_location="cpu",
            weights_only=False
        )

        self.adapter = LinearAdapter(dimension=512)

        if branch == "disease":
            state_dict = adapter_checkpoint["model_state_dict"]
        elif branch == "pest":
            state_dict = adapter_checkpoint["adapter_state_dict"]
        else:
            raise ValueError(f"Branch không hợp lệ: {branch}")

        self.adapter.load_state_dict(
            state_dict,
            strict=True
        )

        self.adapter.to(self.device)
        self.adapter.eval()

        # ----------------------------------------------------
        # LOAD EMBEDDINGS
        # ----------------------------------------------------

        print(f"[CLIP-{branch}] Loading embeddings...")

        cache = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=False
        )

        if branch == "disease":

            self.text_features = cache["text_features"].float()

            self.labels = np.asarray(
                cache["description_labels"]
            )

            self.descriptions = cache["description_texts"]

            self.class_names = list(
                cache["class_names"]
            )

        else:

            self.text_features = cache["embeddings"].float()

            self.labels = np.asarray(
                cache["class_names"]
            )

            self.descriptions = cache["descriptions"]

            self.class_names = sorted(
                set(self.labels.tolist())
            )

        # ----------------------------------------------------
        # VALIDATE CACHE
        # ----------------------------------------------------

        if len(self.labels) != len(self.text_features):
            raise ValueError(
                f"[CLIP-{branch}] Số labels không khớp embeddings."
            )

        if len(self.descriptions) != len(self.labels):
            raise ValueError(
                f"[CLIP-{branch}] Số descriptions không khớp labels."
            )

        if self.text_features.ndim != 2:
            raise ValueError(
                f"[CLIP-{branch}] Embeddings phải là ma trận 2 chiều."
            )

        if self.text_features.shape[1] != 512:
            raise ValueError(
                f"[CLIP-{branch}] Embedding dimension phải là 512."
            )

        self.text_features = F.normalize(
            self.text_features,
            dim=-1
        ).to(self.device)

        print(
            f"[CLIP-{branch}] Ready | "
            f"Records={len(self.labels)} | "
            f"Classes={len(self.class_names)} | "
            f"Dimension={self.text_features.shape[1]} | "
            f"Device={self.device}"
        )

    # ========================================================
    # IMAGE INFERENCE
    # ========================================================

    @torch.inference_mode()
    def predict(self, image_path, top_k=20):

        # Nhận trực tiếp PIL Image hoặc đường dẫn ảnh
        if isinstance(image_path, Image.Image):
            image = image_path.convert("RGB")
        else:
            image = Image.open(image_path).convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # CLIP image encoder
        image_features = self.model.get_image_features(
            **inputs
        )

        # Tương thích các kiểu output khác nhau
        if not isinstance(image_features, torch.Tensor):

            if hasattr(image_features, "pooler_output"):
                image_features = image_features.pooler_output

            elif hasattr(image_features, "image_embeds"):
                image_features = image_features.image_embeds

            else:
                raise TypeError(
                    "Không thể lấy image features từ CLIP output."
                )

        # Linear Adapter
        image_features = self.adapter(image_features)

        image_features = F.normalize(
            image_features,
            dim=-1
        )

        # Cosine similarity
        similarities = (
            image_features @ self.text_features.T
        ).squeeze(0)

        k = min(top_k, similarities.numel())

        scores, indices = torch.topk(
            similarities,
            k=k
        )

        results = []

        for score, index in zip(
            scores.cpu(),
            indices.cpu()
        ):

            idx = int(index)
            label = self.labels[idx]

            if self.branch == "disease":

                class_index = int(label)

                if not 0 <= class_index < len(self.class_names):
                    raise ValueError(
                        f"Class index không hợp lệ: {class_index}"
                    )

                class_name = self.class_names[class_index]

            else:

                class_index = None
                class_name = str(label)

            results.append({
                "kb_row_index": idx,
                "class_index": class_index,
                "class_name": str(class_name),
                "description": str(self.descriptions[idx]),
                "similarity": float(score)
            })

        return results


# ============================================================
# MODEL PATHS
# ============================================================

def get_model_root():

    project_root = Path(__file__).resolve().parents[2]

    package_root = (
        project_root / "AI_PLANT_DOCTOR_PACKAGE"
    )

    model_root = package_root / "models"

    if not model_root.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục models: {model_root}"
        )

    return model_root


# ============================================================
# DISEASE CLIP
# ============================================================

def create_disease_clip(device=None):

    root = get_model_root() / "disease" / "clip"

    return CLIPRetrieval(
        cache_path=(
            root / "frozen_clip_cache_seed_42.pt"
        ),
        adapter_path=(
            root / "linear_adapter_seed_42.pt"
        ),
        branch="disease",
        device=device
    )


# ============================================================
# PEST CLIP
# ============================================================

def create_pest_clip(device=None):

    root = get_model_root() / "pest" / "clip"

    return CLIPRetrieval(
        cache_path=(
            root / "KB2_C3" / "record_embeddings.pt"
        ),
        adapter_path=(
            root / "KB2_C3_LinearAdapter_Best.pt"
        ),
        branch="pest",
        device=device
    )
