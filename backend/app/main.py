

from contextlib import asynccontextmanager

from pathlib import Path

import csv

import traceback

import os

from huggingface_hub import hf_hub_download

import torch

import torch.nn as nn

from torchvision import models, transforms

from fastapi import FastAPI, UploadFile, File, Form, HTTPException

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from PIL import Image

from io import BytesIO

import numpy as np

import pandas as pd

from sentence_transformers import SentenceTransformer

from app.config import (

    DEVICE,

    DISEASE_RESNET,

    PEST_RESNET,

    NUM_DISEASE_CLASSES,

    NUM_PEST_CLASSES,

)

# Both branches use the experiment's fixed class-wise Fusion weights.

IMAGE_WEIGHT = 0.55

TEXT_WEIGHT = 0.45

from app.clip_service import (

    create_disease_clip,

    create_pest_clip,

)

# ============================================================

# 1. MODEL PATHS

# ============================================================

MODEL_ROOT = (

    Path(__file__).resolve().parents[2]

    / "AI_PLANT_DOCTOR_PACKAGE"

    / "models"

)

# ============================================================
# 1.1. DOWNLOAD MODEL FILES FROM PRIVATE HUGGING FACE REPO
# ============================================================

HF_REPO_ID = "dangnehihi/ai-plant-doctor-models"
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
PACKAGE_DIR = MODEL_ROOT.parent

REQUIRED_MODEL_FILES = [
    "models/disease/clip/frozen_clip_cache_seed_42.pt",
    "models/disease/clip/linear_adapter_seed_42.pt",
    "models/disease/knowledge_base/thongke.xlsx",
    "models/disease/resnet50/resnet50_best_val_acc.pth",
    "models/pest/clip/KB2_C3_LinearAdapter_Best.pt",
    "models/pest/clip/KB2_C3/encoded_description_metadata.csv",
    "models/pest/clip/KB2_C3/record_embeddings.pt",
    "models/pest/e5/KB2_C3/encoded_description_metadata.csv",
    "models/pest/e5/KB2_C3/record_embeddings.pt",
    "models/pest/knowledge_base/IP102.xlsx",
    "models/pest/mapping/IP102_Class_Mapping.csv",
    "models/pest/resnet50/best_resnet50_ip102.pth",
]

def ensure_model_files():
    """Ensure all model assets exist locally; download missing files from Hugging Face."""
    missing_files = [
        relative_path
        for relative_path in REQUIRED_MODEL_FILES
        if not (PACKAGE_DIR / relative_path).is_file()
    ]

    if not missing_files:
        print("All 12 model asset files are already available locally.")
        return

    if not HF_TOKEN:
        raise RuntimeError(
            "Thiếu biến môi trường HF_TOKEN. Backend cần HF_TOKEN có quyền Read "
            "để tải model từ repository riêng tư: " + HF_REPO_ID
        )

    print(
        f"Downloading {len(missing_files)} missing model files "
        f"from Hugging Face repository {HF_REPO_ID}..."
    )

    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)

    for index, relative_path in enumerate(missing_files, start=1):
        print(f"[{index}/{len(missing_files)}] Downloading {relative_path}")
        downloaded_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=relative_path,
            repo_type="model",
            token=HF_TOKEN,
            local_dir=str(PACKAGE_DIR),
        )
        print(f"Downloaded: {downloaded_path}")

    still_missing = [
        relative_path
        for relative_path in REQUIRED_MODEL_FILES
        if not (PACKAGE_DIR / relative_path).is_file()
    ]
    if still_missing:
        raise FileNotFoundError(
            "Một số model file vẫn chưa có sau khi tải: " + ", ".join(still_missing)
        )

    print("All model asset files downloaded successfully.")

PEST_MAPPING = (

    MODEL_ROOT

    / "pest"

    / "mapping"

    / "IP102_Class_Mapping.csv"

)

# ============================================================

# 2. E5 MODEL AND KNOWLEDGE BASE PATHS

# ============================================================

E5_MODEL_NAME = "intfloat/multilingual-e5-base"

E5_TEMPERATURE = 0.05

DISEASE_KB_PATH = (

    MODEL_ROOT / "disease" / "knowledge_base" / "thongke.xlsx"

)

PEST_E5_DIR = MODEL_ROOT / "pest" / "e5" / "KB2_C3"

PEST_E5_METADATA_PATH = PEST_E5_DIR / "encoded_description_metadata.csv"

PEST_E5_RECORD_PATH = PEST_E5_DIR / "record_embeddings.pt"

PEST_KB_PATH = MODEL_ROOT / "pest" / "knowledge_base" / "IP102.xlsx"

# ============================================================

# 2. IMAGE TRANSFORM

# ============================================================

RESNET_TRANSFORM = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[0.485, 0.456, 0.406],

        std=[0.229, 0.224, 0.225],

    ),

])

# ============================================================

# 3. LOAD CLASS MAPPING

# ============================================================

def load_class_mapping(mapping_csv, num_classes):

    mapping_path = Path(mapping_csv)

    if not mapping_path.exists():

        raise FileNotFoundError(

            f"Không tìm thấy file mapping: {mapping_path}"

        )

    with open(

        mapping_path,

        "r",

        encoding="utf-8-sig",

        newline=""

    ) as f:

        reader = csv.DictReader(f)

        mapping = list(reader)

    required_columns = {"class_id", "class_name"}

    if not reader.fieldnames or not required_columns.issubset(

        reader.fieldnames

    ):

        raise ValueError(

            "Mapping cần có hai cột class_id và class_name."

        )

    mapping.sort(

        key=lambda row: int(row["class_id"])

    )

    class_ids = [

        int(row["class_id"])

        for row in mapping

    ]

    class_names = [

        row["class_name"].strip()

        for row in mapping

    ]

    if class_ids != list(range(num_classes)):

        raise ValueError(

            "class_id trong mapping không liên tục "

            "hoặc không đúng thứ tự."

        )

    if len(class_names) != num_classes:

        raise ValueError(

            f"Mapping có {len(class_names)} lớp, "

            f"nhưng yêu cầu {num_classes} lớp."

        )

    if len(set(class_names)) != num_classes:

        raise ValueError(

            "Mapping có tên lớp bị trùng."

        )

    return class_names

# ============================================================

# 4. LOAD RESNET50

# ============================================================

def load_resnet(

    checkpoint_path,

    num_classes,

    mapping_csv=None

):

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():

        raise FileNotFoundError(

            f"Không tìm thấy ResNet checkpoint: {checkpoint_path}"

        )

    checkpoint = torch.load(

        checkpoint_path,

        map_location=DEVICE,

        weights_only=False

    )

    # --------------------------------------------------------

    # LẤY CLASS NAMES

    # --------------------------------------------------------

    if mapping_csv is not None:

        class_names = load_class_mapping(

            mapping_csv,

            num_classes

        )

    else:

        class_names = checkpoint.get("class_names")

        if (

            not class_names

            or len(class_names) != num_classes

        ):

            raise ValueError(

                "Class mapping trong checkpoint không hợp lệ."

            )

    # --------------------------------------------------------

    # LẤY STATE DICT

    # --------------------------------------------------------

    if (

        isinstance(checkpoint, dict)

        and "model_state_dict" in checkpoint

    ):

        state_dict = checkpoint["model_state_dict"]

    elif (

        isinstance(checkpoint, dict)

        and "state_dict" in checkpoint

    ):

        state_dict = checkpoint["state_dict"]

    else:

        state_dict = checkpoint

    if not isinstance(state_dict, dict):

        raise TypeError(

            "ResNet checkpoint không chứa state_dict hợp lệ."

        )

    # Xử lý checkpoint có tiền tố module.

    if state_dict and all(

        key.startswith("module.")

        for key in state_dict

    ):

        state_dict = {

            key.replace("module.", "", 1): value

            for key, value in state_dict.items()

        }

    # --------------------------------------------------------

    # KIỂM TRA SỐ OUTPUT

    # --------------------------------------------------------

    if "fc.weight" not in state_dict:

        raise KeyError(

            "Không tìm thấy fc.weight trong checkpoint."

        )

    checkpoint_num_classes = state_dict[

        "fc.weight"

    ].shape[0]

    if checkpoint_num_classes != num_classes:

        raise ValueError(

            f"Checkpoint có {checkpoint_num_classes} output, "

            f"nhưng cấu hình yêu cầu {num_classes}."

        )

    # --------------------------------------------------------

    # KHỞI TẠO RESNET50

    # --------------------------------------------------------

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(

        model.fc.in_features,

        num_classes

    )

    model.load_state_dict(

        state_dict,

        strict=True

    )

    model.to(DEVICE)

    model.eval()

    print(f"Loaded ResNet50: {checkpoint_path}")

    print(f"Number of classes: {len(class_names)}")

    return model, class_names

# ============================================================

# 5. RESNET50 PREDICTION

# ============================================================

def predict_resnet(image, model, class_names, top_k=5):

    image = image.convert("RGB")

    image_tensor = (

        RESNET_TRANSFORM(image)

        .unsqueeze(0)

        .to(DEVICE)

    )

    with torch.no_grad():

        logits = model(image_tensor)

        probabilities = torch.softmax(

            logits,

            dim=1

        )[0]

    if probabilities.numel() != len(class_names):

        raise ValueError(

            "Output ResNet không khớp số class."

        )

    top_k = min(top_k, len(class_names))

    values, indices = torch.topk(

        probabilities,

        k=top_k

    )

    results = []

    for rank, (score, index) in enumerate(

        zip(values.tolist(), indices.tolist()),

        start=1

    ):

        results.append({

            "rank": rank,

            "class_id": int(index),

            "class_name": class_names[index],

            "probability": float(score),

            "percentage": float(score * 100),

        })

    return results

# ============================================================

# 6. AGGREGATE CLIP RESULTS

# ============================================================

def clip_similarity_level(score):
    """Phân mức độ tương đồng CLIP dùng chung cho nhánh bệnh và sâu hại."""
    try:
        score = float(score)
    except (TypeError, ValueError):
        return "Không có dữ liệu"

    if not np.isfinite(score):
        return "Không có dữ liệu"
    if score < 0.25:
        return "Thấp"
    if score < 0.60:
        return "Trung bình"
    return "Cao"


def aggregate_clip_results(results, top_k=5):

    """

    Gom các mô tả CLIP theo class_name.

    CLIP retrieval được sử dụng như một nhánh

    truy xuất mô tả độc lập, không cộng vào Fusion.

    """

    if results is None:

        return []

    # Hỗ trợ trường hợp predict trả về dictionary.

    if isinstance(results, dict):

        if "results" in results:

            results = results["results"]

        else:

            results = [results]

    grouped = {}

    for item in results:

        if not isinstance(item, dict):

            continue

        class_name = (

            item.get("class_name")

            or item.get("label")

        )

        if not class_name:

            continue

        score = item.get(

            "similarity",

            item.get("score", 0.0)

        )

        try:

            score = float(score)

        except (TypeError, ValueError):

            continue

        description = (

            item.get("description")

            or item.get("text")

            or ""

        )

        if class_name not in grouped:

            grouped[class_name] = {

                "class_name": class_name,

                "best_similarity": score,

                "descriptions": [],

            }

        grouped[class_name]["best_similarity"] = max(

            grouped[class_name]["best_similarity"],

            score

        )

        if description:

            grouped[class_name]["descriptions"].append({

                "description": description,

                "similarity": score,

            })

    aggregated = sorted(

        grouped.values(),

        key=lambda item: item["best_similarity"],

        reverse=True

    )

    return aggregated[:top_k]

# ============================================================

# 7. RUN CLIP

# ============================================================

def run_clip(clip_model, image, top_k=20):

    if clip_model is None:

        return {

            "success": False,

            "results": [],

            "message": "CLIP chưa được tải."

        }

    image = image.convert("RGB")

    raw_results = clip_model.predict(

        image,

        top_k=top_k

    )

    aggregated = aggregate_clip_results(

        raw_results,

        top_k=5

    )

    return {

        "success": True,

        "results": aggregated,

        "message": "CLIP retrieval completed."

    }

# ============================================================

# 8. MULTILINGUAL E5 + KNOWLEDGE BASE

# ============================================================

def normalize_class_name(value):

    return (

        str(value).strip().lower()

        .replace("_", " ")

        .replace("-", " ")

        .replace("/", " ")

    )

def softmax_scores(scores, temperature=E5_TEMPERATURE):

    scores = torch.as_tensor(scores, dtype=torch.float32, device=DEVICE)

    return torch.softmax(scores / float(temperature), dim=0)

def load_e5_record_tensor(path):

    if not Path(path).exists():

        raise FileNotFoundError(f"Không tìm thấy E5 embeddings: {path}")

    data = torch.load(path, map_location="cpu", weights_only=False)

    if torch.is_tensor(data):

        tensor = data

    elif isinstance(data, dict):

        tensor = None

        for key in ("record_embeddings", "embeddings", "features"):

            if key in data and torch.is_tensor(data[key]):

                tensor = data[key]

                break

        if tensor is None:

            raise ValueError(

                f"File E5 không có tensor record_embeddings/embeddings/features: {path}"

            )

    else:

        raise TypeError(f"Định dạng E5 embeddings không hợp lệ: {path}")

    return torch.nn.functional.normalize(

        tensor.float(), p=2, dim=-1

    )

def load_disease_e5_knowledge(class_names, e5_model):

    if not DISEASE_KB_PATH.exists():

        raise FileNotFoundError(

            f"Không tìm thấy disease knowledge base: {DISEASE_KB_PATH}"

        )

    kb = pd.read_excel(DISEASE_KB_PATH, engine="openpyxl")

    kb.columns = kb.columns.astype(str).str.strip()

    required = {"class name", "symptoms"}

    missing = required - set(kb.columns)

    if missing:

        raise ValueError(

            f"thongke.xlsx thiếu cột {sorted(missing)}. "

            f"Cột hiện có: {list(kb.columns)}"

        )

    kb = kb.dropna(subset=["class name", "symptoms"]).copy()

    kb["class name"] = kb["class name"].astype(str).str.strip()

    kb["symptoms"] = kb["symptoms"].astype(str).str.strip()

    kb = kb[

        (kb["class name"] != "") &

        (kb["symptoms"] != "") &

        (kb["symptoms"].str.lower() != "nan")

    ].reset_index(drop=True)

    kb_classes = set(kb["class name"].unique())

    model_classes = set(class_names)

    if kb_classes != model_classes:

        raise ValueError(

            "Class mapping thongke.xlsx và Disease ResNet50 không khớp.\n"

            f"Excel only: {sorted(kb_classes - model_classes)}\n"

            f"Model only: {sorted(model_classes - kb_classes)}"

        )

    passages = ["passage: " + value for value in kb["symptoms"].tolist()]

    vectors = e5_model.encode(

        passages,

        batch_size=16,

        convert_to_numpy=True,

        normalize_embeddings=True,

        show_progress_bar=False

    )

    vectors = torch.as_tensor(vectors, dtype=torch.float32, device=DEVICE)

    if vectors.ndim != 2 or vectors.shape[0] != len(kb):

        raise ValueError("Disease E5 embeddings không khớp số dòng knowledge base.")

    class_to_id = {name: idx for idx, name in enumerate(class_names)}

    class_ids = torch.tensor(

        [class_to_id[name] for name in kb["class name"]],

        dtype=torch.long,

        device=DEVICE

    )

    print(

        f"Disease E5 ready | Records={len(kb)} | "

        f"Classes={len(class_names)} | Dimension={vectors.shape[1]}"

    )

    return kb, vectors, class_ids

def load_pest_e5_knowledge(class_names):

    if not PEST_E5_METADATA_PATH.exists():

        raise FileNotFoundError(

            f"Không tìm thấy pest E5 metadata: {PEST_E5_METADATA_PATH}"

        )

    vectors = load_e5_record_tensor(PEST_E5_RECORD_PATH)

    metadata = pd.read_csv(PEST_E5_METADATA_PATH)

    metadata.columns = metadata.columns.astype(str).str.strip()

    possible_columns = (

        "class_name", "class", "class_label", "pest_name", "label"

    )

    class_col = next(

        (col for col in possible_columns if col in metadata.columns),

        None

    )

    if class_col is None:

        raise ValueError(

            "Pest E5 metadata không có cột tên lớp. "

            f"Các cột hiện có: {list(metadata.columns)}"

        )

    if len(metadata) != len(vectors):

        raise ValueError(

            f"Pest E5 metadata có {len(metadata)} records nhưng "

            f"embeddings có {len(vectors)} records."

        )

    if vectors.shape[1] != 768:

        raise ValueError(

            f"Pest E5 cần embedding 768 chiều, nhận được {vectors.shape[1]}."

        )

    class_lookup = {

        normalize_class_name(name): idx

        for idx, name in enumerate(class_names)

    }

    metadata["_class_norm"] = metadata[class_col].apply(normalize_class_name)

    metadata["_class_id"] = metadata["_class_norm"].map(class_lookup)

    if metadata["_class_id"].isna().any():

        unknown = sorted(

            metadata.loc[metadata["_class_id"].isna(), class_col]

            .astype(str).unique().tolist()

        )

        raise ValueError(

            "Pest E5 metadata có class không thuộc mapping IP102: "

            f"{unknown[:20]}"

        )

    class_ids = torch.tensor(

        metadata["_class_id"].astype(int).tolist(),

        dtype=torch.long,

        device=DEVICE

    )

    if class_ids.unique().numel() != len(class_names):

        raise ValueError("Pest E5 embeddings không bao phủ đủ 102 class IP102.")

    vectors = vectors.to(DEVICE)

    print(

        f"Pest E5 ready | Records={len(metadata)} | "

        f"Classes={len(class_names)} | Dimension={vectors.shape[1]}"

    )

    return metadata, vectors, class_ids

def predict_e5_by_class(symptoms, e5_model, record_embeddings, record_class_ids,

                        class_names, temperature=E5_TEMPERATURE):

    if not isinstance(symptoms, str) or not symptoms.strip():

        raise ValueError("Triệu chứng đang rỗng.")

    query_vector = e5_model.encode(

        ["query: " + symptoms.strip()],

        convert_to_tensor=True,

        normalize_embeddings=True,

        show_progress_bar=False

    ).to(DEVICE)

    query_vector = torch.nn.functional.normalize(query_vector.float(), dim=-1)

    if query_vector.shape[-1] != record_embeddings.shape[-1]:

        raise ValueError(

            "Chiều embedding E5 của query không khớp embeddings Knowledge Base."

        )

    with torch.no_grad():

        record_scores = (

            query_vector @ record_embeddings.T

        ).squeeze(0)

        class_scores = torch.full(

            (len(class_names),),

            float("-inf"),

            dtype=torch.float32,

            device=DEVICE

        )

        for class_id in range(len(class_names)):

            mask = record_class_ids == class_id

            if mask.any():

                class_scores[class_id] = record_scores[mask].max()

        if not torch.isfinite(class_scores).all():

            raise ValueError(

                "Knowledge Base E5 thiếu mô tả của một hoặc nhiều class."

            )

        probabilities = softmax_scores(class_scores, temperature)

    return probabilities, query_vector, record_scores, class_scores

def format_class_predictions(probabilities, class_names, top_k=5):

    k = min(top_k, len(class_names))

    values, indices = torch.topk(probabilities, k=k)

    output = []

    for rank, (value, index) in enumerate(

        zip(values.detach().cpu().tolist(), indices.detach().cpu().tolist()),

        start=1

    ):

        output.append({

            "rank": rank,

            "class_id": int(index),

            "class_name": class_names[index],

            "probability": float(value),

            "percentage": float(value * 100)

        })

    return output

def compare_user_text_with_clip_descriptions(

    symptoms,

    clip_result,

    e5_model,

    top_k=5

):

    """

    Đối chiếu triệu chứng người dùng nhập với các mô tả

    mà CLIP đã truy xuất từ ảnh.

    CLIP chỉ truy xuất mô tả từ Knowledge Base.

    E5 chỉ mã hóa/đo độ tương đồng giữa văn bản người dùng

    và các mô tả được CLIP truy xuất.

    Kết quả này không phải dự đoán lớp bệnh/sâu hại.

    """

    if not symptoms or not symptoms.strip():

        return None

    if not clip_result or not clip_result.get("success"):

        return {

            "success": False,

            "input_symptoms": symptoms,

            "matches": [],

            "message": "CLIP retrieval không có kết quả để đối chiếu."

        }

    retrieved = clip_result.get("results", [])

    candidates = []

    for class_item in retrieved:

        source_class = class_item.get("class_name")

        descriptions = class_item.get("descriptions", [])

        for description_item in descriptions:

            description = (

                description_item.get("description")

                or description_item.get("text")

                or ""

            ).strip()

            if not description:

                continue

            try:

                clip_similarity = float(

                    description_item.get("similarity", 0.0)

                )

            except (TypeError, ValueError):

                clip_similarity = 0.0

            candidates.append({

                "source_class_label": source_class,

                "description": description,

                "clip_retrieval_similarity": clip_similarity

            })

    if not candidates:

        return {

            "success": False,

            "input_symptoms": symptoms,

            "matches": [],

            "message": "CLIP không truy xuất được mô tả nào."

        }

    query_embedding = e5_model.encode(

        ["query: " + symptoms.strip()],

        convert_to_tensor=True,

        normalize_embeddings=True,

        show_progress_bar=False

    ).float()

    passage_texts = [

        "passage: " + item["description"]

        for item in candidates

    ]

    passage_embeddings = e5_model.encode(

        passage_texts,

        convert_to_tensor=True,

        normalize_embeddings=True,

        show_progress_bar=False

    ).float()

    query_embedding = torch.nn.functional.normalize(

        query_embedding, p=2, dim=-1

    )

    passage_embeddings = torch.nn.functional.normalize(

        passage_embeddings, p=2, dim=-1

    )

    similarities = (

        query_embedding @ passage_embeddings.T

    ).squeeze(0).detach().cpu().tolist()

    for item, similarity in zip(candidates, similarities):

        item["text_similarity"] = float(similarity)

    candidates.sort(

        key=lambda item: item["text_similarity"],

        reverse=True

    )

    matches = []

    for rank, item in enumerate(candidates[:top_k], start=1):

        matches.append({

            "rank": rank,

            "source_class_label": item["source_class_label"],

            "description": item["description"],

            "text_similarity": item["text_similarity"],

            "clip_retrieval_similarity": item["clip_retrieval_similarity"]

        })

    best = matches[0] if matches else None

    return {

        "success": bool(best),

        "input_symptoms": symptoms,

        "comparison_method": "E5 cosine similarity between user text and CLIP-retrieved descriptions",

        "best_text_similarity": (

            best["text_similarity"] if best else None

        ),

        "best_matched_description": (

            best["description"] if best else None

        ),

        # This label only indicates which KB class the retrieved

        # description belongs to; it is NOT a model prediction.

        "source_class_label": (

            best["source_class_label"] if best else None

        ),

        "matches": matches,

        "message": (

            "Đã đối chiếu triệu chứng người dùng với mô tả CLIP truy xuất."

            if best else "Không có mô tả phù hợp để đối chiếu."

        )

    }

def fuse_full_probabilities(image_probabilities, e5_probabilities, class_names):

    if image_probabilities.numel() != len(class_names):

        raise ValueError("ResNet probabilities không khớp class mapping.")

    if e5_probabilities.numel() != len(class_names):

        raise ValueError("E5 probabilities không khớp class mapping.")

    fusion = (

        float(IMAGE_WEIGHT) * image_probabilities

        + float(TEXT_WEIGHT) * e5_probabilities

    )

    return fusion

# ============================================================

# 8. BRANCH-SPECIFIC KNOWLEDGE OUTPUTS

# ============================================================

def _clean_cell(value):

    if pd.isna(value):

        return ""

    value = str(value).strip()

    return "" if value.lower() in {"nan", "none", "null"} else value

def _disease_knowledge(kb, class_name):

    rows = kb[kb["class name"].astype(str).str.strip() == str(class_name).strip()].copy()

    if rows.empty:

        return {"class_name": class_name, "plant_names": [], "plant_parts": [],

                "disease_names_vi": [], "disease_names_en": [], "symptoms": [],

                "symptom_groups": [], "reasons": [], "sources": []}

    def unique(col):

        if col not in rows.columns:

            return []

        vals=[]; seen=set()

        for x in rows[col].tolist():

            x=_clean_cell(x)

            if x and x not in seen:

                vals.append(x); seen.add(x)

        return vals

    return {

        "class_name": class_name,

        "plant_names": unique("plant name"),

        "plant_parts": unique("plant_part"),

        "disease_names_vi": unique("disease_name"),

        "disease_names_en": unique("name_EN"),

        "symptoms": unique("symptoms"),

        "symptom_groups": unique("symptom_group"),

        "reasons": unique("reason"),

        "sources": unique("source_url"),

    }

def _pest_knowledge(kb, class_name):

    norm = normalize_class_name(class_name)

    rows = kb[kb["_class_norm"] == norm].copy()

    if rows.empty:

        return {"class_name": class_name, "pest_name_vi": "", "pest_name_en": str(class_name).replace("_", " ").title(),

                "identification": [], "damage": [], "symptoms": [], "control": [], "sources": []}

    def values(kind):

        part = rows[rows["description_type"] == kind]

        return list(dict.fromkeys(x for x in part["description"].map(_clean_cell).tolist() if x))

    names = [x for x in rows["pest_name"].map(_clean_cell).tolist() if x]

    urls = [x for x in rows["source_url"].map(_clean_cell).tolist() if x.startswith(("http://", "https://"))]

    return {

        "class_name": class_name,

        "pest_name_vi": names[0] if names else "",

        "pest_name_en": str(class_name).replace("_", " ").title(),

        "identification": values("identification"),

        "damage": values("damage"),

        "symptoms": values("symptoms"),

        "control": values("control"),

        "sources": list(dict.fromkeys(urls)),

    }

def _ranked_knowledge(class_predictions, knowledge_fn, kb):

    output=[]

    for item in (class_predictions or []):

        entry=knowledge_fn(kb, item["class_name"])

        entry["rank"] = item["rank"]

        entry["percentage"] = item.get("percentage")

        if knowledge_fn is _disease_knowledge:

            vi = " / ".join(entry.get("disease_names_vi", []))

            en = " / ".join(entry.get("disease_names_en", []))

            entry["display_name"] = f"{vi} ({en})" if vi and en else (vi or en or item["class_name"])

        else:

            vi = entry.get("pest_name_vi") or ""

            en = entry.get("pest_name_en") or ""

            entry["display_name"] = f"{vi} ({en})" if vi else (en or item["class_name"])

        output.append(entry)

    return output

def _add_display_names(predictions, knowledge_fn, kb):

    output=[]

    for item in (predictions or []):

        copied=dict(item)

        info=knowledge_fn(kb, copied["class_name"])

        if knowledge_fn is _disease_knowledge:

            vi=" / ".join(info.get("disease_names_vi", []))

            en=" / ".join(info.get("disease_names_en", []))

            copied["display_name"] = f"{vi} ({en})" if vi and en else (vi or en or copied["class_name"])

        else:

            vi=info.get("pest_name_vi") or ""

            en=info.get("pest_name_en") or ""

            copied["display_name"] = f"{vi} ({en})" if vi else (en or copied["class_name"])

        output.append(copied)

    return output

# ============================================================

# 8. FASTAPI LIFESPAN

# ============================================================

@asynccontextmanager

async def lifespan(app: FastAPI):

    print("\n========================================")

    print("       STARTING AI PLANT DOCTOR")

    print("========================================")

    print("Device:", DEVICE)

    # Ensure model files are present before loading any model.
    ensure_model_files()

    # --------------------------------------------------------

    # LOAD DISEASE RESNET50

    # --------------------------------------------------------

    print("\n[1/4] Loading disease ResNet50...")

    (

        app.state.disease_model,

        app.state.disease_classes

    ) = load_resnet(

        DISEASE_RESNET,

        NUM_DISEASE_CLASSES

    )

    # --------------------------------------------------------

    # LOAD PEST RESNET50

    # --------------------------------------------------------

    print("\n[2/4] Loading pest ResNet50...")

    (

        app.state.pest_model,

        app.state.pest_classes

    ) = load_resnet(

        PEST_RESNET,

        NUM_PEST_CLASSES,

        mapping_csv=PEST_MAPPING

    )

    # --------------------------------------------------------

    # LOAD DISEASE CLIP

    # --------------------------------------------------------

    print("\n[3/4] Loading disease CLIP...")

    app.state.disease_clip = create_disease_clip()

    # --------------------------------------------------------

    # LOAD PEST CLIP

    # --------------------------------------------------------

    print("\n[4/4] Loading pest CLIP...")

    app.state.pest_clip = create_pest_clip()

    # --------------------------------------------------------

    # LOAD SHARED MULTILINGUAL E5

    # --------------------------------------------------------

    print("\n[5] Loading Multilingual-E5...")

    app.state.e5_model = SentenceTransformer(

        E5_MODEL_NAME,

        device=str(DEVICE)

    )

    app.state.e5_model.eval()

    # Disease E5: mã hóa symptom rows trong thongke.xlsx.

    print("\n[6] Loading disease E5 knowledge base...")

    (

        app.state.disease_kb,

        app.state.disease_e5_embeddings,

        app.state.disease_e5_class_ids

    ) = load_disease_e5_knowledge(

        app.state.disease_classes,

        app.state.e5_model

    )

    # Pest E5: dùng embeddings KB2-C3 đã được tạo sẵn.

    print("\n[7] Loading pest E5 knowledge base...")

    (

        app.state.pest_e5_metadata,

        app.state.pest_e5_embeddings,

        app.state.pest_e5_class_ids

    ) = load_pest_e5_knowledge(

        app.state.pest_classes

    )

    # Branch-specific display knowledge bases (used only for result details).

    app.state.pest_display_kb = pd.read_excel(PEST_KB_PATH, sheet_name="Normalized_Knowledge", engine="openpyxl")

    app.state.pest_display_kb.columns = app.state.pest_display_kb.columns.astype(str).str.strip()

    required_pest_cols = {"class_name", "pest_name", "description_type", "description", "source_url"}

    missing_pest_cols = required_pest_cols - set(app.state.pest_display_kb.columns)

    if missing_pest_cols:

        raise ValueError(f"IP102.xlsx thiếu cột: {sorted(missing_pest_cols)}")

    app.state.pest_display_kb["_class_norm"] = app.state.pest_display_kb["class_name"].map(normalize_class_name)

    for col in ("pest_name", "description_type", "description", "source_url"):

        app.state.pest_display_kb[col] = app.state.pest_display_kb[col].map(_clean_cell)

    app.state.pest_display_kb["description_type"] = app.state.pest_display_kb["description_type"].str.lower()

    print("\n========================================")

    print("       ALL MODELS LOADED")

    print("========================================")

    yield

    print("\nShutting down AI Plant Doctor...")

# ============================================================

# 9. CREATE FASTAPI APP

# ============================================================

app = FastAPI(

    title="AI Plant Doctor API",

    description="API nhận diện bệnh cây trồng và sâu hại.",

    version="1.0.0",

    lifespan=lifespan

)

# ============================================================
# 10. SERVE FRONTEND (ONE NGROK TUNNEL)
# ============================================================

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

# Phục vụ CSS, JavaScript và tài nguyên tĩnh của website.
app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")
app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")


# ============================================================

# 10. CORS

# ============================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=["*"],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],

)

# ============================================================

# 11. ROOT ENDPOINT

# ============================================================

@app.get("/")
async def root():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/index.html")
async def index_page():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/disease.html")
async def disease_page():
    return FileResponse(FRONTEND_DIR / "disease.html")


@app.get("/pest.html")
async def pest_page():
    return FileResponse(FRONTEND_DIR / "pest.html")

# ============================================================

# 12. HEALTH CHECK

# ============================================================

@app.get("/api/health")

async def health_check():

    return {

        "success": True,

        "status": "healthy",

        "device": str(DEVICE),

        "models": {

            "disease_resnet": (

                hasattr(app.state, "disease_model")

            ),

            "pest_resnet": (

                hasattr(app.state, "pest_model")

            ),

            "disease_clip": (

                hasattr(app.state, "disease_clip")

            ),

            "pest_clip": (

                hasattr(app.state, "pest_clip")

            ),

            "e5_model": hasattr(app.state, "e5_model"),

            "disease_e5": hasattr(app.state, "disease_e5_embeddings"),

            "pest_e5": hasattr(app.state, "pest_e5_embeddings"),

        },

        "classes": {

            "disease": len(

                getattr(app.state, "disease_classes", [])

            ),

            "pest": len(

                getattr(app.state, "pest_classes", [])

            ),

        }

    }

# ============================================================

# 13. READ IMAGE

# ============================================================

async def read_image(file: UploadFile):

    try:

        contents = await file.read()

        image = Image.open(

            BytesIO(contents)

        ).convert("RGB")

        return image

    except Exception as e:

        raise HTTPException(

            status_code=400,

            detail=f"Không thể đọc ảnh: {str(e)}"

        )

# ============================================================

# 14. DISEASE ANALYSIS

# ============================================================

@app.post("/api/disease/analyze")

async def analyze_disease(

    file: UploadFile = File(...),

    symptoms: str = Form("")

):

    try:

        image = await read_image(file)

        # A. RESNET50 IMAGE PREDICTION

        image_tensor = (

            RESNET_TRANSFORM(image).unsqueeze(0).to(DEVICE)

        )

        with torch.no_grad():

            image_logits = app.state.disease_model(image_tensor)

            image_probabilities = torch.softmax(image_logits, dim=1)[0]

        image_predictions = format_class_predictions(

            image_probabilities,

            app.state.disease_classes,

            top_k=5

        )

        # B. CLIP INDEPENDENT IMAGE-TO-DESCRIPTION RETRIEVAL

        clip_result = run_clip(

            app.state.disease_clip, image, top_k=20

        )

        symptoms = symptoms.strip()

        text_predictions = None

        fusion_predictions = None

        comparison = None

        final_predictions = image_predictions

        final_method = "ResNet50"

        # C. E5 + KNOWLEDGE BASE + FUSION (only if text supplied)

        if symptoms:

            (

                e5_probabilities,

                query_vector,

                record_scores,

                class_scores

            ) = predict_e5_by_class(

                symptoms,

                app.state.e5_model,

                app.state.disease_e5_embeddings,

                app.state.disease_e5_class_ids,

                app.state.disease_classes

            )

            text_predictions = format_class_predictions(

                e5_probabilities,

                app.state.disease_classes,

                top_k=5

            )

            fusion_probabilities = fuse_full_probabilities(

                image_probabilities,

                e5_probabilities,

                app.state.disease_classes

            )

            fusion_predictions = format_class_predictions(

                fusion_probabilities,

                app.state.disease_classes,

                top_k=5

            )

            final_predictions = fusion_predictions

            final_method = "Fusion (ResNet50 + E5)"

            comparison = compare_user_text_with_clip_descriptions(

                symptoms,

                clip_result,

                app.state.e5_model,

                top_k=5

            )

        return {

            "success": True,

            "mode": "disease",

            "message": "Phân tích bệnh cây hoàn tất.",

            "final_method": final_method,

            "final_prediction": final_predictions[0],

            "image_prediction": image_predictions,

            "text_prediction": text_predictions,

            "fusion_prediction": fusion_predictions,

            "clip_retrieval": clip_result,

            "clip_text_comparison": comparison,

            "symptom_comparison": comparison,

            "top5": {

                "resnet50": _add_display_names(image_predictions, _disease_knowledge, app.state.disease_kb),

                "e5": _add_display_names(text_predictions, _disease_knowledge, app.state.disease_kb) if text_predictions else None,

                "fusion": _add_display_names(fusion_predictions, _disease_knowledge, app.state.disease_kb) if fusion_predictions else None

            },

            "knowledge_base": _ranked_knowledge(

                final_predictions[:5], _disease_knowledge, app.state.disease_kb

            ),

            "analysis_summary": {

                "mode": "Ảnh + Văn bản" if symptoms else "Chỉ hình ảnh",

                "final_class": final_predictions[0]["class_name"],

                "final_method": final_method,

                "fusion_used": bool(symptoms),

                "fusion_weights": {"resnet": 0.55, "e5": 0.45} if symptoms else None,

                "clip_role": "Truy xuất mô tả triệu chứng từ ảnh; không dự đoán lớp và không tham gia Fusion."

            },

            "details": {

                "symptoms_received": bool(symptoms),

                "fusion_weights": {

                    "resnet": float(IMAGE_WEIGHT),

                    "e5": float(TEXT_WEIGHT)

                },

                "text_status": "completed" if symptoms else "not_requested",

                "clip_status": "completed" if clip_result["success"] else "not_loaded",

                "clip_in_fusion": False,

                "clip_role": "image-to-knowledge-base symptom description retrieval only",

                "comparison_role": "E5 compares user-entered symptoms with CLIP-retrieved descriptions"

            }

        }

    except HTTPException:

        raise

    except Exception as e:

        traceback.print_exc()

        raise HTTPException(

            status_code=500,

            detail=f"Lỗi phân tích bệnh cây: {str(e)}"

        )

# ============================================================

# 15. PEST ANALYSIS

# ============================================================

@app.post("/api/pest/analyze")

async def analyze_pest(

    file: UploadFile = File(...),

    symptoms: str = Form("")

):

    try:

        image = await read_image(file)

        # A. RESNET50 IMAGE PREDICTION

        image_tensor = (

            RESNET_TRANSFORM(image).unsqueeze(0).to(DEVICE)

        )

        with torch.no_grad():

            image_logits = app.state.pest_model(image_tensor)

            image_probabilities = torch.softmax(image_logits, dim=1)[0]

        image_predictions = format_class_predictions(

            image_probabilities,

            app.state.pest_classes,

            top_k=5

        )

        # B. CLIP INDEPENDENT IMAGE-TO-DESCRIPTION RETRIEVAL

        clip_result = run_clip(

            app.state.pest_clip, image, top_k=20

        )

        symptoms = symptoms.strip()

        text_predictions = None

        fusion_predictions = None

        comparison = None

        final_predictions = image_predictions

        final_method = "ResNet50"

        # C. E5 KB2-C3 + FUSION

        if symptoms:

            (

                e5_probabilities,

                query_vector,

                record_scores,

                class_scores

            ) = predict_e5_by_class(

                symptoms,

                app.state.e5_model,

                app.state.pest_e5_embeddings,

                app.state.pest_e5_class_ids,

                app.state.pest_classes

            )

            text_predictions = format_class_predictions(

                e5_probabilities,

                app.state.pest_classes,

                top_k=5

            )

            fusion_probabilities = fuse_full_probabilities(

                image_probabilities,

                e5_probabilities,

                app.state.pest_classes

            )

            fusion_predictions = format_class_predictions(

                fusion_probabilities,

                app.state.pest_classes,

                top_k=5

            )

            final_predictions = fusion_predictions

            final_method = "Fusion (ResNet50 + E5)"

            comparison = compare_user_text_with_clip_descriptions(

                symptoms,

                clip_result,

                app.state.e5_model,

                top_k=5

            )

        return {

            "success": True,

            "mode": "pest",

            "message": "Phân tích sâu hại hoàn tất.",

            "final_method": final_method,

            "final_prediction": final_predictions[0],

            "image_prediction": image_predictions,

            "text_prediction": text_predictions,

            "fusion_prediction": fusion_predictions,

            "clip_retrieval": clip_result,

            "clip_text_comparison": comparison,

            "symptom_comparison": comparison,

            "top5": {

                "resnet50": _add_display_names(image_predictions, _pest_knowledge, app.state.pest_display_kb),

                "e5": _add_display_names(text_predictions, _pest_knowledge, app.state.pest_display_kb) if text_predictions else None,

                "fusion": _add_display_names(fusion_predictions, _pest_knowledge, app.state.pest_display_kb) if fusion_predictions else None

            },

            "knowledge_base": _ranked_knowledge(

                final_predictions[:5], _pest_knowledge, app.state.pest_display_kb

            ),

            "analysis_summary": {

                "mode": "Ảnh + Văn bản" if symptoms else "Chỉ hình ảnh",

                "final_class": final_predictions[0]["class_name"],

                "final_method": final_method,

                "fusion_used": bool(symptoms),

                "fusion_weights": {"resnet": 0.55, "e5": 0.45} if symptoms else None,

                "clip_role": "Truy xuất mô tả từ ảnh trên KB2-C3; không lọc ứng viên E5 và không tham gia Fusion."

            },

            "details": {

                "symptoms_received": bool(symptoms),

                "fusion_weights": {

                    "resnet": float(IMAGE_WEIGHT),

                    "e5": float(TEXT_WEIGHT)

                },

                "text_status": "completed" if symptoms else "not_requested",

                "clip_status": "completed" if clip_result["success"] else "not_loaded",

                "clip_in_fusion": False,

                "clip_role": "image-to-knowledge-base symptom description retrieval only",

                "comparison_role": "E5 compares user-entered symptoms with CLIP-retrieved descriptions"

            }

        }

    except HTTPException:

        raise

    except Exception as e:

        traceback.print_exc()

        raise HTTPException(

            status_code=500,

            detail=f"Lỗi phân tích sâu hại: {str(e)}"

        )
