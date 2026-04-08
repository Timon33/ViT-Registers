import os
import glob
import torch
import matplotlib.pyplot as plt
from model import vit_small_patch14, vit_large_patch14
from visualize import (
    load_image,
    extract_attention,
    plot_token_norms,
    plot_attention_maps,
    plot_patch_token_norms,
)
from load_weights import load_dinov2_weights


def run_experiment(image_path, output_dir="experiment_results"):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Running experiments on image: {image_path}")

    # Load and preprocess image
    img_tensor, original_img = load_image(image_path, img_size=518)

    models_to_test = [
        {
            "name": "DINOv2_Small",
            "id": "facebook/dinov2-small",
            "registers": 0,
            "model_fn": vit_small_patch14,
        },
        {
            "name": "DINOv2_Registers_Small",
            "id": "facebook/dinov2-with-registers-small",
            "registers": 4,
            "model_fn": vit_small_patch14,
        },
        {
            "name": "DINOv2_Large",
            "id": "facebook/dinov2-large",
            "registers": 0,
            "model_fn": vit_large_patch14,
        },
        {
            "name": "DINOv2_Registers_Large",
            "id": "facebook/dinov2-with-registers-large",
            "registers": 4,
            "model_fn": vit_large_patch14,
        },
    ]

    for config in models_to_test:
        print(f"\n--- Processing {config['name']} ---")

        # Initialize model
        model = config["model_fn"](num_registers=config["registers"])

        # Load weights
        load_dinov2_weights(model, config["id"])

        # Extract features and attention
        print("Extracting features and attention...")
        features, attn_weights = extract_attention(model, img_tensor)

        # Plot Token Norms
        print("Generating Token Norms plot...")
        fig_norms = plot_token_norms(features, num_registers=config["registers"])
        norms_path = os.path.join(output_dir, f"{config['name']}_token_norms.png")
        fig_norms.savefig(norms_path, bbox_inches="tight")
        plt.close(fig_norms)
        print(f"Saved to {norms_path}")

        # Plot Attention Maps
        print("Generating Attention Maps...")
        fig_attn = plot_attention_maps(
            attn_weights, original_img, num_registers=config["registers"]
        )
        attn_path = os.path.join(output_dir, f"{config['name']}_attention_maps.png")
        fig_attn.savefig(attn_path, bbox_inches="tight")
        plt.close(fig_attn)
        print(f"Saved to {attn_path}")

        # Plot Patch Token Norm Heatmap
        print("Generating Patch Token Norms map...")
        fig_patch_norms = plot_patch_token_norms(
            features, original_img, num_registers=config["registers"]
        )
        patch_norms_path = os.path.join(
            output_dir, f"{config['name']}_patch_norms_map.png"
        )
        fig_patch_norms.savefig(patch_norms_path, bbox_inches="tight")
        plt.close(fig_patch_norms)
        print(f"Saved to {patch_norms_path}")

    print("\nExperiments completed successfully!")


if __name__ == "__main__":
    # Look for an image in data/images/
    image_files = glob.glob("data/images/*.*")
    if not image_files:
        print("No images found in data/images/. Please place a test image there.")
    else:
        # Use the first image found
        run_experiment(image_files[0])
