# CNN for Image Recognition

Sample PyTorch code and architecture diagrams for an image recognition project using Convolutional Neural Networks.

## Project Structure

```text
.
+-- cnn_model.py
+-- train.py
+-- predict.py
+-- requirements.txt
`-- diagrams
    +-- cnn_architecture.md
    `-- training_pipeline.md
```

## Setup

The self-contained demo only needs Python, NumPy, and Pillow. Those are already available in many Python installs.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Demo

Run this first to confirm the project works on your machine:

```powershell
python demo_cnn_numpy.py
```

Or double-click:

```text
run_demo.bat
```

The demo creates synthetic images of circles, squares, and triangles, trains a tiny CNN-style classifier, and saves output files to:

```text
demo_output/
+-- tiny_cnn_demo.npz
+-- sample_images.png
`-- prediction.json
```

This path is intentionally lightweight so it runs even when PyTorch is not installed.

If VS Code shows missing-import warnings in `train.py` or `predict.py`, those files are for the optional PyTorch workflow. The demo file `demo_cnn_numpy.py` is the one that runs on your current Python install.

## Dataset Layout

The training script expects an image folder dataset like this:

```text
data/
+-- train/
|   +-- cat/
|   +-- dog/
|   `-- ...
`-- val/
    +-- cat/
    +-- dog/
    `-- ...
```

Each class gets its own folder. The folder name becomes the class label.

## Train

For a real image folder dataset, install the PyTorch dependencies from `requirements.txt`, then run:

```bash
python train.py --data-dir data --epochs 10 --batch-size 32 --image-size 128
```

The script saves the best validation model to:

```text
checkpoints/best_cnn.pt
```

## Predict

```bash
python predict.py --checkpoint checkpoints/best_cnn.pt --image path\to\image.jpg
```

## CNN Architecture Summary

This example uses a compact CNN that is easy to train on a small custom dataset:

1. Input image resized to `128 x 128`.
2. Three convolution blocks for feature extraction.
3. Global average pooling to reduce feature maps.
4. Fully connected classifier for final class probabilities.

See [diagrams/cnn_architecture.md](diagrams/cnn_architecture.md) and [diagrams/training_pipeline.md](diagrams/training_pipeline.md) for Mermaid diagrams.
