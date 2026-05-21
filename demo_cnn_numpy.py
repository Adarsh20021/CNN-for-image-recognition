import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


CLASS_NAMES = ["circle", "square", "triangle"]


class TinyCNN:
    """Small CNN-style classifier using NumPy for a dependency-light demo.

    The convolution filters are fixed edge detectors. A trainable softmax layer
    learns to classify the pooled feature maps.
    """

    def __init__(self, num_classes: int, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.filters = np.array(
            [
                [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
                [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
                [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                [[1, 0, -1], [0, 0, 0], [-1, 0, 1]],
            ],
            dtype=np.float32,
        )
        feature_count = self.filters.shape[0] * 4 * 4
        self.weights = rng.normal(0, 0.02, size=(feature_count, num_classes)).astype(np.float32)
        self.bias = np.zeros(num_classes, dtype=np.float32)
        self.feature_mean = np.zeros((1, feature_count), dtype=np.float32)
        self.feature_std = np.ones((1, feature_count), dtype=np.float32)

    def _convolve(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape
        maps = []
        for kernel in self.filters:
            feature_map = np.zeros((height - 2, width - 2), dtype=np.float32)
            for row in range(height - 2):
                for col in range(width - 2):
                    patch = image[row : row + 3, col : col + 3]
                    feature_map[row, col] = np.sum(patch * kernel)
            maps.append(np.maximum(feature_map, 0.0))
        return np.stack(maps)

    @staticmethod
    def _adaptive_average_pool(feature_maps: np.ndarray, output_size: int = 4) -> np.ndarray:
        channels, height, width = feature_maps.shape
        pooled = np.zeros((channels, output_size, output_size), dtype=np.float32)
        row_edges = np.linspace(0, height, output_size + 1, dtype=np.int64)
        col_edges = np.linspace(0, width, output_size + 1, dtype=np.int64)

        for channel in range(channels):
            for row in range(output_size):
                for col in range(output_size):
                    patch = feature_maps[channel, row_edges[row] : row_edges[row + 1], col_edges[col] : col_edges[col + 1]]
                    pooled[channel, row, col] = patch.mean()
        return pooled.reshape(-1)

    def _extract_raw_features(self, images: np.ndarray) -> np.ndarray:
        return np.stack([self._adaptive_average_pool(self._convolve(image)) for image in images])

    def extract_features(self, images: np.ndarray) -> np.ndarray:
        features = self._extract_raw_features(images)
        return (features - self.feature_mean) / self.feature_std

    def predict_proba_from_features(self, features: np.ndarray) -> np.ndarray:
        logits = features @ self.weights + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self.predict_proba_from_features(self.extract_features(images))

    def fit(self, train_images: np.ndarray, train_labels: np.ndarray, epochs: int, lr: float) -> None:
        raw_features = self._extract_raw_features(train_images)
        self.feature_mean = raw_features.mean(axis=0, keepdims=True)
        self.feature_std = raw_features.std(axis=0, keepdims=True) + 1e-6
        features = (raw_features - self.feature_mean) / self.feature_std
        num_samples = len(train_labels)

        for epoch in range(1, epochs + 1):
            probabilities = self.predict_proba_from_features(features)
            one_hot = np.eye(self.weights.shape[1], dtype=np.float32)[train_labels]
            grad_logits = (probabilities - one_hot) / num_samples

            self.weights -= lr * (features.T @ grad_logits)
            self.bias -= lr * grad_logits.sum(axis=0)

            if epoch == 1 or epoch == epochs or epoch % 20 == 0:
                loss = -np.log(probabilities[np.arange(num_samples), train_labels] + 1e-8).mean()
                accuracy = (probabilities.argmax(axis=1) == train_labels).mean()
                print(f"epoch {epoch:03d} | loss {loss:.4f} | accuracy {accuracy:.4f}")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            weights=self.weights,
            bias=self.bias,
            filters=self.filters,
            feature_mean=self.feature_mean,
            feature_std=self.feature_std,
        )

    @classmethod
    def load(cls, path: Path):
        data = np.load(path)
        model = cls(num_classes=data["bias"].shape[0])
        model.weights = data["weights"]
        model.bias = data["bias"]
        model.filters = data["filters"]
        model.feature_mean = data["feature_mean"]
        model.feature_std = data["feature_std"]
        return model


def draw_shape(label: int, image_size: int, rng: np.random.Generator) -> np.ndarray:
    image = Image.new("L", (image_size, image_size), 0)
    draw = ImageDraw.Draw(image)

    margin = int(image_size * 0.18)
    jitter = int(image_size * 0.08)
    left = margin + int(rng.integers(-jitter, jitter + 1))
    top = margin + int(rng.integers(-jitter, jitter + 1))
    right = image_size - margin + int(rng.integers(-jitter, jitter + 1))
    bottom = image_size - margin + int(rng.integers(-jitter, jitter + 1))

    if label == 0:
        draw.ellipse([left, top, right, bottom], fill=255)
    elif label == 1:
        draw.rectangle([left, top, right, bottom], fill=255)
    else:
        points = [(image_size // 2, top), (left, bottom), (right, bottom)]
        draw.polygon(points, fill=255)

    pixels = np.asarray(image, dtype=np.float32) / 255.0
    noise = rng.normal(0.0, 0.03, size=pixels.shape).astype(np.float32)
    return np.clip(pixels + noise, 0.0, 1.0)


def make_dataset(samples_per_class: int, image_size: int, seed: int):
    rng = np.random.default_rng(seed)
    images = []
    labels = []
    for label in range(len(CLASS_NAMES)):
        for _ in range(samples_per_class):
            images.append(draw_shape(label, image_size, rng))
            labels.append(label)
    return np.stack(images), np.array(labels, dtype=np.int64)


def save_preview_grid(images: np.ndarray, labels: np.ndarray, path: Path, count: int = 9) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tile_size = images.shape[1]
    grid = Image.new("RGB", (tile_size * 3, tile_size * 3), "white")
    for index in range(min(count, len(images))):
        image = Image.fromarray((images[index] * 255).astype(np.uint8), mode="L").convert("RGB")
        x = (index % 3) * tile_size
        y = (index // 3) * tile_size
        grid.paste(image, (x, y))
        ImageDraw.Draw(grid).text((x + 2, y + 2), CLASS_NAMES[labels[index]], fill=(255, 0, 0))
    grid.save(path)


def main():
    parser = argparse.ArgumentParser(description="Run a self-contained CNN-style image recognition demo.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--samples-per-class", type=int, default=40)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("demo_output"))
    args = parser.parse_args()

    train_images, train_labels = make_dataset(args.samples_per_class, args.image_size, seed=11)
    test_images, test_labels = make_dataset(10, args.image_size, seed=99)

    model = TinyCNN(num_classes=len(CLASS_NAMES))
    model.fit(train_images, train_labels, epochs=args.epochs, lr=0.8)

    probabilities = model.predict_proba(test_images)
    predictions = probabilities.argmax(axis=1)
    test_accuracy = (predictions == test_labels).mean()

    checkpoint = args.output_dir / "tiny_cnn_demo.npz"
    preview = args.output_dir / "sample_images.png"
    prediction_report = args.output_dir / "prediction.json"

    model.save(checkpoint)
    save_preview_grid(test_images, test_labels, preview)

    first_prediction = {
        "actual": CLASS_NAMES[int(test_labels[0])],
        "predicted": CLASS_NAMES[int(predictions[0])],
        "confidence": float(probabilities[0, predictions[0]]),
        "test_accuracy": float(test_accuracy),
        "checkpoint": str(checkpoint),
        "preview_image": str(preview),
    }
    prediction_report.write_text(json.dumps(first_prediction, indent=2), encoding="utf-8")

    print(f"test accuracy: {test_accuracy:.4f}")
    print(f"first image actual: {first_prediction['actual']}")
    print(f"first image predicted: {first_prediction['predicted']}")
    print(f"confidence: {first_prediction['confidence']:.4f}")
    print(f"saved checkpoint: {checkpoint}")
    print(f"saved preview image: {preview}")
    print(f"saved report: {prediction_report}")


if __name__ == "__main__":
    main()
