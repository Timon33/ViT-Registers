"""Make the two result figures: [CLS] attention, and token norms per layer.

    uv run python src/figures.py
"""

import os

import matplotlib.pyplot as plt
import torch
import torchvision.transforms as T
from PIL import Image

from load_weights import load_dinov2_weights
from model import vit_large_patch14

IMAGES = ["data/images/kingfisher.jpg", "data/images/tabby.jpg"]
MODELS = [
    ("without registers", "facebook/dinov2-large", 0),
    ("with 4 registers", "facebook/dinov2-with-registers-large", 4),
]
SIZE = 518
OUT = "results"


def load_square(path):
    """Centre-crop, so the image is not squashed into the model's square input."""
    img = T.Compose([T.Resize(SIZE), T.CenterCrop(SIZE)])(
        Image.open(path).convert("RGB")
    )
    x = T.Compose(
        [T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    )(img)
    return img, x.unsqueeze(0)


def run(model_id, registers):
    """Per image: last-block [CLS] attention over patches, and all token norms."""
    model = vit_large_patch14(num_registers=registers)
    load_dinov2_weights(model, model_id)
    model.eval()
    norms = []
    for block in model.blocks:
        block.register_forward_hook(lambda m, i, o: norms.append(o[0].norm(dim=-1)))
    results = []
    for path in IMAGES:
        norms.clear()
        with torch.no_grad():
            model(load_square(path)[1])
        attn = model.blocks[-1].attn.attn_weights[0].mean(0)[0, 1 + registers :]
        results.append((attn / attn.sum(), torch.stack(norms)))
    return results


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = [run(model_id, registers) for _, model_id, registers in MODELS]

    fig, axes = plt.subplots(len(IMAGES), 3, figsize=(9.6, 3.35 * len(IMAGES)))
    for row, path in enumerate(IMAGES):
        axes[row, 0].imshow(load_square(path)[0])
        for col, ((label, _, _), res) in enumerate(zip(MODELS, runs), start=1):
            attn = res[row][0]
            axes[row, col].imshow(attn.reshape(37, 37), cmap="gray")
            axes[row, col].set_xlabel(f"top patch: {attn.max():.1%} of patch attention")
            if row == 0:
                axes[row, col].set_title(label)
    axes[0, 0].set_title("input")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(h_pad=2)
    fig.savefig(f"{OUT}/cls-attention.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), sharey=True)
    layers = range(1, 25)
    for ax, (label, _, registers), res in zip(axes, MODELS, runs):
        n = res[0][1]
        patches = n[:, 1 + registers :]
        ax.plot(layers, patches.max(1).values, "k-", label="highest patch")
        ax.plot(layers, patches.median(1).values, color="0.6", label="median patch")
        if registers:
            top = n[:, 1 : 1 + registers].max(1).values
            ax.plot(layers, top, "k--", label="highest register")
        ax.set_yscale("log")
        ax.set_title(label)
        ax.set_xlabel("layer")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    axes[0].set_ylabel("token L2 norm")
    fig.tight_layout()
    fig.savefig(f"{OUT}/norms-by-layer.png", dpi=150)

    for (label, _, registers), res in zip(MODELS, runs):
        for path, (attn, n) in zip(IMAGES, res):
            p = n[:, 1 + registers :]
            t = attn.argmax().item()
            print(f"{label} | {path} | top patch {divmod(t, 37)} {attn[t]:.1%}")
            print("  max    ", [round(v) for v in p.max(1).values.tolist()])
            print("  median ", [round(v) for v in p.median(1).values.tolist()])
            print("  top-attended patch", [round(v) for v in p[:, t].tolist()])
            if registers:
                print("  register", [round(v) for v in n[:, 1:5].max(1).values.tolist()])


if __name__ == "__main__":
    main()
