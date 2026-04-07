# Agents and Research Plan

This document outlines the specific autonomous agents and research loops used to investigate the "Vision Transformers Need Registers" paper.

## 1. Setup & Architecture Agent
- **Goal:** Set up a clean, minimal PyTorch implementation of the Vision Transformer (ViT) that explicitly includes the `[REG]` tokens.
- **Why:** The official repositories (like `timm` or `torchvision`) are often bloated with support for dozens of variants. For a seminar reproduction, a clean, readable forward pass is critical for understanding where the registers are injected and how they are handled in the sequence.

## 2. Weights & State Dict Agent
- **Goal:** Download official pre-trained weights (DINOv2) from Meta and map them to our custom architecture.
- **Why:** Training a ViT on ImageNet-22k from scratch takes thousands of GPU hours. We must reuse the pre-trained weights. The core challenge is mapping the keys of the official `state_dict` (which might have nested names like `student.blocks.0.attn.qkv.weight`) to our cleaner implementation.

## 3. Visualization Engine Agent
- **Goal:** Build the visualization pipeline to replicate Figures 1, 7, and 15 from the paper.
- **Outputs:**
    1. **Norm Distributions:** Plotting the L2 norm of the `[CLS]`, `[REG]`, and spatial patch tokens at the output of the final Transformer block. This visually proves the paper's claim that the registers "absorb" the high-norm outlier patches.
    2. **Attention Maps:** Extracting the attention weights from the `[CLS]` token and all `[REG]` tokens to the spatial patches, reshaping them, and overlaying them on the original image.

## 4. Modal Cloud Agent
- **Goal:** Wrap the entire pipeline in a Modal `@app.function`.
- **Why:** The seminar requires running this on limited local compute. By abstracting the heavy lifting (loading the model, performing inference, and extracting attention maps) to Modal, users can generate the plots locally without needing a dedicated GPU.
