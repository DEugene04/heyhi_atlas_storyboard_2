"""Settings of the H3 Image Studio. Everything can be overridden with an environment variable."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COMFY_URL = os.environ.get("H3_COMFY_URL", "http://127.0.0.1:8188")
STORAGE = Path(os.environ.get("H3_IMAGE_STUDIO_STORAGE", ROOT / "_storage" / "h3_image_studio"))
HOST = os.environ.get("H3_STUDIO_HOST", "0.0.0.0")
PORT = int(os.environ.get("H3_STUDIO_PORT", "8110"))

# File names inside ComfyUI/models (scripts/download_models.py puts them there).
UNET = "minimax_h3_image_pruned_int8_convrot.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VAE = "minimax_h3_image_vae_fp16.safetensors"
SWAP_LORA = "h3_image_character_swap_v1.safetensors"
ENHANCER_LLM = "qwen3.5_9b_w4a8_gptq.safetensors"

# "Official - euler 6": the model is distilled for 6 steps at cfg 1.0 with the euler sampler.
SAMPLER = "euler"
SCHEDULER = "simple"
DEFAULT_STEPS = 6
DEFAULT_CFG = 1.0

MAX_PICTURES = 16                     # the model takes up to 16 reference pictures
ENHANCER_MAX_TOKENS = 2048
VISION_PIXELS = 1024 * 1024           # the enhancer LLM reads pictures at about 1 MP
