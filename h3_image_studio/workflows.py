"""ComfyUI graphs (API format) for the two things the Studio runs: one image, and one prompt enhancement.

Both use ComfyUI's own nodes only; nothing has to be installed in ComfyUI besides the models.
"""
from __future__ import annotations

from . import config
from .enhancer import SWAP


def generate_graph(*, mode: str, prompt: str, width: int, height: int, seed: int, steps: int, cfg: float,
                   pictures: list[str]) -> tuple[dict, str]:
    """One image. `pictures` are names inside ComfyUI's input folder, in <Picture N> order.

    Returns (graph, id of the node whose output is the image).
    """
    graph: dict = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": config.UNET, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader",
                 "inputs": {"clip_name": config.TEXT_ENCODER, "type": "minimax", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": config.VAE}},
    }
    model = ["unet", 0]
    if mode == SWAP:                  # the swap LoRA is only used in Swap mode
        graph["lora"] = {"class_type": "LoraLoaderModelOnly",
                         "inputs": {"model": model, "lora_name": config.SWAP_LORA, "strength_model": 1.0}}
        model = ["lora", 0]

    conditioning = {"clip": ["clip", 0], "vae": ["vae", 0], "prompt": prompt, "width": width, "height": height}
    for i, name in enumerate(pictures, start=1):
        graph[f"picture{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        conditioning[f"images.image_{i}"] = [f"picture{i}", 0]
    graph["conditioning"] = {"class_type": "MiniMaxH3ImageConditioning", "inputs": conditioning}
    graph["negative"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["conditioning", 0]}}
    graph["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": model, "seed": seed, "steps": steps, "cfg": cfg,
        "sampler_name": config.SAMPLER, "scheduler": config.SCHEDULER,
        "positive": ["conditioning", 0], "negative": ["negative", 0], "latent_image": ["conditioning", 1],
        "denoise": 1.0}}
    graph["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["vae", 0]}}
    graph["result"] = {"class_type": "PreviewImage", "inputs": {"images": ["decode", 0]}}
    return graph, "result"


def enhance_graph(*, system_prompt: str, prompt: str, seed: int, pictures: list[str]) -> tuple[dict, str]:
    """The prompt-writer LLM (Qwen3.5 9B) reading the task template + the user's prompt (+ pictures).

    Sampling is the one SatoDive uses for the official enhancer: temperature 1.0, top-k 20, top-p 0.95, no thinking.
    Returns (graph, id of the node whose output holds the text).
    """
    generate = {
        "clip": ["clip", 0], "prompt": prompt, "max_length": config.ENHANCER_MAX_TOKENS,
        "sampling_mode": "on", "sampling_mode.temperature": 1.0, "sampling_mode.top_k": 20,
        "sampling_mode.top_p": 0.95, "sampling_mode.min_p": 0.0, "sampling_mode.repetition_penalty": 1.0,
        "sampling_mode.presence_penalty": 0.0, "sampling_mode.seed": seed,
        "thinking": False, "use_default_template": True, "mtp": "auto", "system_prompt": ["system", 0],
    }
    graph: dict = {
        "clip": {"class_type": "CLIPLoader",
                 "inputs": {"clip_name": config.ENHANCER_LLM, "type": "minimax", "device": "default"}},
        "system": {"class_type": "PrimitiveString", "inputs": {"value": system_prompt}},
    }
    for i, name in enumerate(pictures, start=1):
        graph[f"picture{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        generate[f"images.image{i}"] = [f"picture{i}", 0]
    graph["generate"] = {"class_type": "TextGenerateV2", "inputs": generate}
    graph["text"] = {"class_type": "PreviewAny", "inputs": {"source": ["generate", 0]}}
    return graph, "text"
