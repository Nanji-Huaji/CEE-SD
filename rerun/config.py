"""family('tiny')['cloud'] is a Runner spec. Devices are visible CUDA ordinals."""
import json
import os
from pathlib import Path

MODELS = json.loads(Path(__file__).with_name("models.json").read_text())


def family(name):
    root = Path(os.getenv("SD_MODEL_ROOT", "~/sd-exp/models")).expanduser()
    return {role: dict(spec, folder=root / spec["folder"])
            for role, spec in MODELS[name].items()}


def eos_ids(folder):
    for name in ("generation_config.json", "config.json"):
        path = Path(folder) / name
        if path.exists():
            value = json.loads(path.read_text()).get("eos_token_id")
            if isinstance(value, int):
                return (value,)
            if isinstance(value, list) and value and all(isinstance(i, int) for i in value):
                return tuple(value)
    raise ValueError(f"No EOS token IDs in {folder}")
