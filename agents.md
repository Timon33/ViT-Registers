# Vision Transformers Need Registers (Replication)

This repository contains a PyTorch implementation replicating the core findings of the paper ["Vision Transformers Need Registers"](https://arxiv.org/abs/2309.16588) (ICLR 2024) by Meta AI (FAIR). 

The paper shows that large Vision Transformers naturally develop "artifact" tokens—patches in background areas that the model repurposes to store global information. By explicitly adding learnable `[REG]` (register) tokens to the sequence, the model offloads this behavior, resulting in clean, interpretable attention maps and improved dense prediction performance.


## Agents/LLMs

Always use context7 to find up-to-date documentation!

## Project Structure

```text
├── src/
│   ├── model.py       # ViT implementation from scratch with register support
│   ├── weights.py     # Utility to download and map official DINOv2 weights
│   └── visualize.py   # Visualization scripts for token norms and attention maps
├── data/
│   ├── images/        # Sample images for testing
│   └── weights/       # Downloaded checkpoint weights
├── presentations/     # Output directory for generated plots and slides
└── main.py            # Local and remote (Modal) entrypoint
```

## Setup

We use `uv` (or `pip`) for dependency management:

```bash
uv pip install -r pyproject.toml
# OR manually:
pip install torch torchvision matplotlib modal scikit-learn requests pillow
```

## Usage

This project supports running visualizations locally (on CPU/GPU) or dispatching them to Modal for serverless cloud execution.

### Local Execution
```bash
# Run with default sample image using ViT-Small and 4 registers
python main.py

# Specify model and image
python main.py --image data/images/my_image.jpg --model vitb14 --registers 4
```

### Remote Execution via Modal
If you have limited local compute and have set up Modal:
```bash
modal run main.py --remote
```

## What it Does
1. Downloads the official pre-trained DINOv2 weights (with registers).
2. Maps them into our custom, transparent PyTorch ViT implementation.
3. Extracts the feature norms to prove that the register tokens absorb the high-norm outlier behavior.
4. Generates interpretable attention maps of the `[CLS]` token and the `[REG]` tokens to the spatial patches.
