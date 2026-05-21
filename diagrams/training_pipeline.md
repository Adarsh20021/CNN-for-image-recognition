# Training Pipeline Diagram

```mermaid
flowchart TD
    A["Image Folder Dataset"] --> B["Train / Validation Split"]
    B --> C["Image Transforms"]
    C --> D["Resize"]
    C --> E["Augmentation<br/>flip + rotation"]
    C --> F["Normalize"]
    D --> G["DataLoader"]
    E --> G
    F --> G
    G --> H["SimpleCNN"]
    H --> I["CrossEntropyLoss"]
    I --> J["Backpropagation"]
    J --> K["Adam Optimizer"]
    K --> H
    H --> L["Validation Accuracy"]
    L --> M{"Best so far?"}
    M -- "yes" --> N["Save checkpoint"]
    M -- "no" --> O["Continue training"]
```

## Flow Summary

1. Images are read from class-named folders.
2. Training images receive light augmentation.
3. The CNN learns feature maps from edges, textures, parts, and object-level patterns.
4. Validation accuracy is checked after every epoch.
5. The best model checkpoint is saved for inference.
