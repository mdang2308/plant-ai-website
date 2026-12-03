
import torch
import torch.nn as nn
from torchvision import models

from app.config import (
    DEVICE,
    NUM_DISEASE_CLASSES,
    NUM_PEST_CLASSES,
    DISEASE_RESNET_PATH,
    PEST_RESNET_PATH
)


def load_checkpoint(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {path}"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location=DEVICE
        )

    return checkpoint


def get_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint không có định dạng dict.")

    possible_keys = [
        "state_dict",
        "model_state_dict",
        "model"
    ]

    for key in possible_keys:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]

    return checkpoint


def build_resnet50(num_classes, checkpoint_path):
    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    checkpoint = load_checkpoint(checkpoint_path)
    state_dict = get_state_dict(checkpoint)

    # Xử lý trường hợp checkpoint lưu bằng DataParallel
    cleaned_state_dict = {}

    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key.replace("module.", "", 1)

        cleaned_state_dict[key] = value

    model.load_state_dict(
        cleaned_state_dict,
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    return model


def load_models():
    print("Đang tải ResNet50 bệnh cây...")

    disease_model = build_resnet50(
        num_classes=NUM_DISEASE_CLASSES,
        checkpoint_path=DISEASE_RESNET_PATH
    )

    print("Đang tải ResNet50 IP102...")

    pest_model = build_resnet50(
        num_classes=NUM_PEST_CLASSES,
        checkpoint_path=PEST_RESNET_PATH
    )

    print("Đã tải xong hai mô hình ResNet50.")

    return {
        "disease_resnet": disease_model,
        "pest_resnet": pest_model
    }
