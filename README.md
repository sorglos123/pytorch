# MNIST Digit Classifier — PyTorch from Scratch

First PyTorch project. A simple MLP that classifies handwritten digits (0–9) from the MNIST dataset.

## What I built

- No pretrained models, no sklearn — everything from scratch
- Custom training loop with CrossEntropyLoss + Adam optimizer
- Iterated on architecture to improve accuracy

## Architecture

```
Input (784) → Linear → ReLU → Dropout(0.2) → Linear → ReLU → Dropout(0.2) → Output (10)
             [256 units]                      [128 units]
```

## Results

| Setup | Errors (of 10,000) | Accuracy |
|---|---|---|
| 1 hidden layer, 5 epochs | ~280 | ~97.2% |
| 2 hidden layers, 15 epochs | ~212 | ~97.9% |
| 2 hidden layers + Dropout, 15 epochs | **155** | **98.5%** |

## Key learnings

- Flattening 28×28 images to 784-dim vectors loses spatial structure — a CNN would do better
- Extra layers increase model capacity but need Dropout to avoid overfitting
- Dropout randomly disables 20% of neurons per batch, forcing the network to learn more robust representations
- The training loop is the same principle as LLM training: forward pass → loss → backprop → weight update


