"""Check this ViT against the Hugging Face reference implementation.

    uv run --with transformers python src/verify.py
"""

import torch
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from transformers import (
    Dinov2Config,
    Dinov2Model,
    Dinov2WithRegistersConfig,
    Dinov2WithRegistersModel,
)

from load_weights import load_dinov2_weights
from model import vit_large_patch14, vit_small_patch14
from visualize import load_image

SMALL = dict(hidden_size=384, num_hidden_layers=12, num_attention_heads=6)
LARGE = dict(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16)

MODELS = [
    ("facebook/dinov2-small", vit_small_patch14, SMALL, 0),
    ("facebook/dinov2-with-registers-small", vit_small_patch14, SMALL, 4),
    ("facebook/dinov2-large", vit_large_patch14, LARGE, 0),
    ("facebook/dinov2-with-registers-large", vit_large_patch14, LARGE, 4),
]


def main(image="data/images/kingfisher.jpg"):
    x, _ = load_image(image, img_size=518)
    for model_id, build, size, registers in MODELS:
        ours = build(num_registers=registers)
        load_dinov2_weights(ours, model_id)
        with torch.no_grad():
            out = ours.eval()(x)
        del ours

        size = dict(size, image_size=518, patch_size=14)
        if registers:
            config = Dinov2WithRegistersConfig(num_register_tokens=registers, **size)
            reference = Dinov2WithRegistersModel(config)
        else:
            reference = Dinov2Model(Dinov2Config(**size))
        reference.load_state_dict(
            load_file(hf_hub_download(model_id, "model.safetensors")), strict=True
        )
        with torch.no_grad():
            expected = reference.eval()(x).last_hidden_state
        del reference

        error = ((out - expected).norm() / expected.norm()).item()
        print(f"{model_id}: relative error {error:.1e}")
        assert error < 1e-4


if __name__ == "__main__":
    main()
