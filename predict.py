# pyright: reportMissingImports=false, reportMissingModuleSource=false
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from cnn_model import SimpleCNN


def load_image(path: Path, image_size: int):
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    image = Image.open(path).convert("RGB")
    return transform(image).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description="Run CNN image classification on one image.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    class_names = checkpoint["class_names"]
    image_size = checkpoint["image_size"]

    model = SimpleCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image = load_image(args.image, image_size).to(device)
    with torch.no_grad():
        logits = model(image)
        probabilities = torch.softmax(logits, dim=1)[0]
        confidence, predicted_index = probabilities.max(dim=0)

    print(f"class: {class_names[predicted_index.item()]}")
    print(f"confidence: {confidence.item():.4f}")


if __name__ == "__main__":
    main()
