import torch
from PIL import Image
from torchvision import transforms


IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def preprocess_image(image: Image.Image, device):
    image = image.convert("RGB")
    tensor = IMAGE_TRANSFORM(image)
    return tensor.unsqueeze(0).to(device)


@torch.no_grad()
def predict_resnet(model, image, class_names, device, top_k=5):
    tensor = preprocess_image(image, device)

    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0]

    if probabilities.numel() != len(class_names):
        raise ValueError("Số đầu ra ResNet không khớp số class.")

    values, indices = torch.topk(
        probabilities,
        k=min(top_k, len(class_names))
    )

    results = []

    for value, index in zip(values.cpu(), indices.cpu()):
        results.append({
            "class_name": class_names[int(index)],
            "score": float(value)
        })

    return results, probabilities.cpu().numpy()