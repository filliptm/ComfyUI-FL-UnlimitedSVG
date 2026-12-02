import logging
from pathlib import Path

import folder_paths
from huggingface_hub import snapshot_download


MODEL_FOLDER = "unlimited_svg"
MODEL_NAME = "Unlimited-SVG"
LORA_SUBDIR = "loras"
REPO = "baidu/Unlimited-SVG"
REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"
WEIGHTS = "model-00001-of-000001.safetensors"
TOKENIZER = "tokenizer.json"
FILES = (WEIGHTS, TOKENIZER, "config.json", "LICENSE")


def ensure_model_files(download_if_missing):
    """Returns (weights path, tokenizer path), downloading the pinned revision when missing."""
    for root in folder_paths.get_folder_paths(MODEL_FOLDER):
        path = Path(root) / MODEL_NAME
        if (path / WEIGHTS).is_file() and (path / TOKENIZER).is_file():
            return path / WEIGHTS, path / TOKENIZER
    target = Path(folder_paths.get_folder_paths(MODEL_FOLDER)[0]) / MODEL_NAME
    if not download_if_missing:
        raise FileNotFoundError(
            f"{MODEL_NAME} not found in {target}. Enable download_if_missing or download https://huggingface.co/{REPO} there."
        )
    logging.info("Downloading %s (6.7 GB) from %s to %s", MODEL_NAME, REPO, target)
    snapshot_download(REPO, revision=REVISION, allow_patterns=list(FILES), local_dir=target)
    return target / WEIGHTS, target / TOKENIZER


def list_loras():
    """Returns sorted list of LoRA .safetensors filenames under models/unlimited_svg/loras/."""
    names = set()
    for root in folder_paths.get_folder_paths(MODEL_FOLDER):
        lora_dir = Path(root) / LORA_SUBDIR
        if lora_dir.is_dir():
            for f in lora_dir.glob("*.safetensors"):
                if f.is_file():
                    names.add(f.name)
    return ["none"] + sorted(names)


def resolve_lora_path(name):
    """Safely resolves a LoRA filename inside models/unlimited_svg/loras/ (rejects path traversal)."""
    if not name or name == "none":
        return None
    if Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError(f"Invalid UnlimitedSVG LoRA name: {name}")
    for root in folder_paths.get_folder_paths(MODEL_FOLDER):
        base = (Path(root) / LORA_SUBDIR).resolve()
        candidate = (base / name).resolve()
        if candidate.parent == base and candidate.is_file():
            return candidate
    raise FileNotFoundError(f"UnlimitedSVG LoRA not found: {name}")
