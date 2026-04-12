import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as T
import numpy as np


def load_image(image_path, img_size=224):
    """Loads an image and applies standard ImageNet preprocessing"""
    img = Image.open(image_path).convert("RGB")

    transform = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    img_tensor = transform(img)
    if not isinstance(img_tensor, torch.Tensor):
        img_tensor = T.ToTensor()(img_tensor)
    return img_tensor.unsqueeze(0), img


def extract_attention(model, img_tensor):
    """
    Runs the image through the model and extracts the attention weights
    from the last layer, as well as the features before the final LayerNorm.
    """
    model.eval()

    pre_norm_features = {}

    def hook(module, input, output):
        pre_norm_features["out"] = output

    handle = model.blocks[-1].register_forward_hook(hook)

    with torch.no_grad():
        _ = model(img_tensor)

    handle.remove()

    # We want to plot the norm of the tokens BEFORE the final LayerNorm
    features = pre_norm_features["out"]

    # The attention hook was saved in the last block's attention module
    attn_weights = model.blocks[-1].attn.attn_weights

    return features, attn_weights


def plot_token_norms(features, num_registers=0):
    """
    Plots the L2 norm of the output features (CLS, Registers, Patches).
    Replicates Figure 7 / Figure 15 in the paper.
    """
    # Features shape: [1, 1 + num_registers + num_patches, C]
    features = features.squeeze(0)  # [N, C]

    cls_token = features[0:1]
    reg_tokens = (
        features[1 : 1 + num_registers]
        if num_registers > 0
        else torch.empty(0, features.size(1))
    )
    patch_tokens = features[1 + num_registers :]

    cls_norm = torch.norm(cls_token, dim=1).item()
    reg_norms = torch.norm(reg_tokens, dim=1).tolist()
    patch_norms = torch.norm(patch_tokens, dim=1).tolist()

    plt.figure(figsize=(10, 6))

    # Plot histogram of patch norms
    plt.hist(patch_norms, bins=50, color="gray", alpha=0.7, label="Patch Tokens")

    # Plot vertical lines for CLS and Registers
    plt.axvline(
        cls_norm, color="red", linestyle="--", label=f"CLS Norm: {cls_norm:.1f}"
    )

    for i, rn in enumerate(reg_norms):
        plt.axvline(rn, color="blue", linestyle=":", label=f"Reg {i} Norm: {rn:.1f}")

    plt.xlabel("L2 Norm")
    plt.semilogy()
    plt.ylabel("Frequency")
    plt.title("Distribution of Token Norms at Last Layer")
    plt.legend()
    plt.grid(True, alpha=0.3)
    return plt.gcf()


def plot_attention_maps(attn_weights, original_img, num_registers=0, patch_size=14):
    """
    Plots the attention map from the [CLS] token and the register tokens
    to all the spatial patch tokens.
    Replicates Figure 1 and Figure 9 in the paper.
    """
    # attn_weights shape: (B, num_heads, N, N)
    # We average across all heads:
    attn = attn_weights[0].mean(dim=0)  # [N, N]

    # The first token is CLS. Then come registers. Then patches.
    num_patches = attn.shape[0] - 1 - num_registers
    h = w = int(np.sqrt(num_patches))

    tokens_to_plot = [("CLS", 0)]
    for i in range(num_registers):
        tokens_to_plot.append((f"Reg {i}", 1 + i))

    fig, axes = plt.subplots(
        1, len(tokens_to_plot) + 1, figsize=(4 * (len(tokens_to_plot) + 1), 4)
    )

    # Plot original image
    axes[0].imshow(original_img)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Plot attention for CLS and each register
    for ax, (name, idx) in zip(axes[1:], tokens_to_plot):
        # Extract attention from 'idx' token to all patch tokens
        spatial_attn = attn[idx, 1 + num_registers :]  # [num_patches]

        # Reshape to 2D
        spatial_attn = spatial_attn.reshape(h, w).cpu().numpy()

        # Resize attention map to image size
        spatial_attn = Image.fromarray(spatial_attn)
        spatial_attn = spatial_attn.resize(
            original_img.size, resample=Image.Resampling.NEAREST
        )
        spatial_attn = np.array(spatial_attn)

        ax.imshow(original_img)
        ax.imshow(spatial_attn, cmap="jet", alpha=0.5, interpolation="nearest")
        ax.set_title(f"{name} Attention")
        ax.axis("off")

    plt.tight_layout()
    return fig


def plot_patch_token_norms(features, original_img, num_registers=0):
    """
    Plots the L2 norm of the spatial patch tokens as a heatmap overlaid on the original image.
    Helps visualize where the high-norm "artifact" tokens are located.
    """
    # features shape: [1, 1 + num_registers + num_patches, C]
    features = features.squeeze(0)  # [N, C]

    # Extract only the patch tokens
    patch_tokens = features[1 + num_registers :]

    # Calculate L2 norms for each patch token
    patch_norms = torch.norm(patch_tokens, dim=1)

    # Reshape to 2D grid
    num_patches = patch_norms.shape[0]
    h = w = int(np.sqrt(num_patches))
    patch_norms = patch_norms.reshape(h, w).cpu().numpy()

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    # Resize norms map to image size
    norms_img = Image.fromarray(patch_norms)
    norms_img = norms_img.resize(original_img.size, resample=Image.Resampling.NEAREST)
    norms_img = np.array(norms_img)

    ax.imshow(original_img)
    # Overlay the norm heatmap
    im = ax.imshow(norms_img, cmap="jet", alpha=0.5, interpolation="nearest")

    ax.set_title("Patch Token L2 Norms")
    ax.axis("off")

    # Add a colorbar to show the actual norm values
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    return fig
