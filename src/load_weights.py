import torch
import safetensors.torch
from huggingface_hub import hf_hub_download


def load_dinov2_weights(model, model_id="facebook/dinov2-small"):
    """
    Downloads and maps HuggingFace DINOv2 safetensors weights to our custom model.
    """
    print(f"Loading weights from {model_id}...")
    try:
        model_path = hf_hub_download(repo_id=model_id, filename="model.safetensors")
    except Exception as e:
        print(f"Failed to download model.safetensors, trying pytorch_model.bin... {e}")
        try:
            model_path = hf_hub_download(repo_id=model_id, filename="pytorch_model.bin")
            state_dict = torch.load(model_path, map_location="cpu")
        except Exception as e2:
            # Fail loudly: returning here would leave the model randomly initialised.
            raise RuntimeError(f"Could not load weights for {model_id}") from e2
    else:
        state_dict = safetensors.torch.load_file(model_path)

    # Some models might have "dinov2." prefix if they are fine-tuned classifiers.
    # We strip it if it exists.
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("dinov2."):
            k = k.replace("dinov2.", "")
        new_state_dict[k] = v
    state_dict = new_state_dict

    mapped_state_dict = {}

    # 1. Embeddings
    mapped_state_dict["cls_token"] = state_dict["embeddings.cls_token"]
    mapped_state_dict["pos_embed"] = state_dict["embeddings.position_embeddings"]
    mapped_state_dict["patch_embed.proj.weight"] = state_dict[
        "embeddings.patch_embeddings.projection.weight"
    ]
    mapped_state_dict["patch_embed.proj.bias"] = state_dict[
        "embeddings.patch_embeddings.projection.bias"
    ]

    if "embeddings.register_tokens" in state_dict and model.num_registers > 0:
        mapped_state_dict["register_tokens"] = state_dict["embeddings.register_tokens"]

    # 2. Transformer Blocks
    num_blocks = len(model.blocks)
    for i in range(num_blocks):
        prefix_hf = f"encoder.layer.{i}."
        prefix_our = f"blocks.{i}."

        # Norm 1
        mapped_state_dict[prefix_our + "norm1.weight"] = state_dict[
            prefix_hf + "norm1.weight"
        ]
        mapped_state_dict[prefix_our + "norm1.bias"] = state_dict[
            prefix_hf + "norm1.bias"
        ]

        # Attention (QKV concatenated in our model)
        q_w = state_dict[prefix_hf + "attention.attention.query.weight"]
        k_w = state_dict[prefix_hf + "attention.attention.key.weight"]
        v_w = state_dict[prefix_hf + "attention.attention.value.weight"]
        mapped_state_dict[prefix_our + "attn.qkv.weight"] = torch.cat(
            [q_w, k_w, v_w], dim=0
        )

        q_b = state_dict[prefix_hf + "attention.attention.query.bias"]
        k_b = state_dict[prefix_hf + "attention.attention.key.bias"]
        v_b = state_dict[prefix_hf + "attention.attention.value.bias"]
        mapped_state_dict[prefix_our + "attn.qkv.bias"] = torch.cat(
            [q_b, k_b, v_b], dim=0
        )

        # Attention Proj
        mapped_state_dict[prefix_our + "attn.proj.weight"] = state_dict[
            prefix_hf + "attention.output.dense.weight"
        ]
        mapped_state_dict[prefix_our + "attn.proj.bias"] = state_dict[
            prefix_hf + "attention.output.dense.bias"
        ]

        # Layer Scale 1
        if prefix_hf + "layer_scale1.lambda1" in state_dict:
            mapped_state_dict[prefix_our + "ls1.gamma"] = state_dict[
                prefix_hf + "layer_scale1.lambda1"
            ]

        # Norm 2
        mapped_state_dict[prefix_our + "norm2.weight"] = state_dict[
            prefix_hf + "norm2.weight"
        ]
        mapped_state_dict[prefix_our + "norm2.bias"] = state_dict[
            prefix_hf + "norm2.bias"
        ]

        # MLP
        mapped_state_dict[prefix_our + "mlp.fc1.weight"] = state_dict[
            prefix_hf + "mlp.fc1.weight"
        ]
        mapped_state_dict[prefix_our + "mlp.fc1.bias"] = state_dict[
            prefix_hf + "mlp.fc1.bias"
        ]
        mapped_state_dict[prefix_our + "mlp.fc2.weight"] = state_dict[
            prefix_hf + "mlp.fc2.weight"
        ]
        mapped_state_dict[prefix_our + "mlp.fc2.bias"] = state_dict[
            prefix_hf + "mlp.fc2.bias"
        ]

        # Layer Scale 2
        if prefix_hf + "layer_scale2.lambda1" in state_dict:
            mapped_state_dict[prefix_our + "ls2.gamma"] = state_dict[
                prefix_hf + "layer_scale2.lambda1"
            ]

    # 3. Final LayerNorm
    mapped_state_dict["norm.weight"] = state_dict["layernorm.weight"]
    mapped_state_dict["norm.bias"] = state_dict["layernorm.bias"]

    # Load into model
    missing_keys, unexpected_keys = model.load_state_dict(
        mapped_state_dict, strict=False
    )

    if missing_keys:
        print(f"Warning: Missing keys: {missing_keys}")
    if unexpected_keys:
        print(f"Warning: Unexpected keys: {unexpected_keys}")

    print(f"Successfully loaded weights from {model_id}.")
    return model


if __name__ == "__main__":
    from model import vit_small_patch14

    # Quick test to see if mapping works
    model = vit_small_patch14(num_registers=0)
    load_dinov2_weights(model, "facebook/dinov2-small")

    model_reg = vit_small_patch14(num_registers=4)
    load_dinov2_weights(model_reg, "facebook/dinov2-with-registers-small")
