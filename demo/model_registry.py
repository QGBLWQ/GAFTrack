from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

from lib.test.parameter.gaftrack import parameters as build_parameters


class ModelRegistry:
    def __init__(self, config: Dict[str, Any]):
        self.server_cfg = config["server"]
        self.models_cfg = config["models"]

    def get(self, model_key: str) -> Dict[str, Any]:
        if model_key not in self.models_cfg:
            raise KeyError(f"Unknown model key: {model_key}")
        return self.models_cfg[model_key]

    def build_params(self, model_key: str):
        model_cfg = self.get(model_key)
        params = build_parameters(model_cfg["yaml_name"])
        params.parameter_name = model_cfg["yaml_name"]
        params.debug = getattr(params, "debug", 0)
        params.save_all_boxes = getattr(params, "save_all_boxes", False)
        checkpoint_path = model_cfg.get("checkpoint_path")
        if checkpoint_path:
            params.checkpoint = checkpoint_path
        else:
            checkpoint_root = self.server_cfg["checkpoint_root"]
            params.checkpoint = os.path.join(
                checkpoint_root,
                "train",
                "gaftrack",
                model_cfg["yaml_name"],
                "checkpoints",
                f"GAFTrack_ep{params.cfg.TEST.EPOCH:04d}.pth.tar",
            )
        return params

    def validate_paths(self) -> None:
        project_root = Path(self.server_cfg["project_root"])
        dataset_root = Path(self.server_cfg["dataset_root"])
        checkpoint_root = Path(self.server_cfg["checkpoint_root"])
        if not project_root.exists():
            raise FileNotFoundError(f"project_root not found: {project_root}")
        if not dataset_root.exists():
            raise FileNotFoundError(f"dataset_root not found: {dataset_root}")
        if not checkpoint_root.exists():
            raise FileNotFoundError(f"checkpoint_root not found: {checkpoint_root}")
        for model_key, model_cfg in self.models_cfg.items():
            checkpoint_path = model_cfg.get("checkpoint_path")
            if checkpoint_path and not Path(checkpoint_path).is_file():
                raise FileNotFoundError(
                    f"Checkpoint not found for model '{model_key}': {checkpoint_path}"
                )
