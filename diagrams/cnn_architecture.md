# CNN Architecture Diagram

```mermaid
flowchart LR
    A["Input Image<br/>3 x 128 x 128"] --> B["Conv Block 1<br/>Conv2D 3->32<br/>BatchNorm + ReLU<br/>MaxPool"]
    B --> C["Feature Maps<br/>32 x 64 x 64"]
    C --> D["Conv Block 2<br/>Conv2D 32->64<br/>BatchNorm + ReLU<br/>MaxPool"]
    D --> E["Feature Maps<br/>64 x 32 x 32"]
    E --> F["Conv Block 3<br/>Conv2D 64->128<br/>BatchNorm + ReLU<br/>MaxPool"]
    F --> G["Feature Maps<br/>128 x 16 x 16"]
    G --> H["Global Average Pool<br/>128 x 1 x 1"]
    H --> I["Flatten<br/>128"]
    I --> J["Dropout<br/>p = 0.3"]
    J --> K["Linear Layer<br/>128 -> number of classes"]
    K --> L["Softmax Probabilities"]
```

## Layer Table

| Stage | Operation | Output shape |
| --- | --- | --- |
| Input | RGB image | `3 x 128 x 128` |
| Block 1 | Conv2D, BatchNorm, ReLU, MaxPool | `32 x 64 x 64` |
| Block 2 | Conv2D, BatchNorm, ReLU, MaxPool | `64 x 32 x 32` |
| Block 3 | Conv2D, BatchNorm, ReLU, MaxPool | `128 x 16 x 16` |
| Pooling | AdaptiveAvgPool2d | `128 x 1 x 1` |
| Classifier | Flatten, Dropout, Linear | `num_classes` |
