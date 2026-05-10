from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


class ConfigError(RuntimeError):
    pass


DEMO_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_ROOT.parent


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file must contain a mapping: {path}")
    return data


def _resolve_path(raw_value: str, base_dir: Path) -> str:
    if not raw_value:
        return raw_value
    path = Path(raw_value)
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())


def load_server_config(config_path: str | None = None) -> Dict[str, Any]:
    path = Path(config_path) if config_path else DEMO_ROOT / "config" / "server.yaml"
    data = _load_yaml(path)
    server = data.get("server")
    models = data.get("models")
    if not isinstance(server, dict):
        raise ConfigError("server.yaml missing 'server' section")
    if not isinstance(models, dict) or not models:
        raise ConfigError("server.yaml missing 'models' section")

    required_server_keys = ["host", "port", "project_root", "dataset_root", "checkpoint_root"]
    for key in required_server_keys:
        if key not in server:
            raise ConfigError(f"server.yaml missing server.{key}")

    base_dir = PROJECT_ROOT
    server["dataset_root"] = _resolve_path(str(server["dataset_root"]), base_dir)
    server["checkpoint_root"] = _resolve_path(str(server["checkpoint_root"]), base_dir)

    for key, model_cfg in models.items():
        if not isinstance(model_cfg, dict):
            raise ConfigError(f"models.{key} must be a mapping")
        if "yaml_name" not in model_cfg:
            raise ConfigError(f"models.{key}.yaml_name is required")
        if "display_name" not in model_cfg:
            model_cfg["display_name"] = key
        model_cfg["checkpoint_path"] = _resolve_path(str(model_cfg.get("checkpoint_path", "")), base_dir)

    return {"server": server, "models": models, "config_path": str(path)}


def load_client_config(config_path: str | None = None) -> Dict[str, Any]:
    path = Path(config_path) if config_path else DEMO_ROOT / "config" / "client.yaml"
    data = _load_yaml(path)
    client = data.get("client")
    if not isinstance(client, dict):
        raise ConfigError("client.yaml missing 'client' section")

    required_client_keys = [
        "api_base_url", "dataset_root", "compare_mode", "show_score", "show_gate_weights", "show_gate_curve",
        "playback_interval_ms", "display_fps", "difference_iou_threshold", "initial_buffer_seconds", "batch_size",
        "buffer_low_watermark", "buffer_high_watermark"
    ]
    for key in required_client_keys:
        if key not in client:
            raise ConfigError(f"client.yaml missing client.{key}")

    base_dir = PROJECT_ROOT
    client["dataset_root"] = _resolve_path(str(client["dataset_root"]), base_dir)
    raw_difference_threshold = client["difference_iou_threshold"]
    if isinstance(raw_difference_threshold, bool):
        raise ConfigError("client.difference_iou_threshold must be a numeric value")
    try:
        client["difference_iou_threshold"] = float(raw_difference_threshold)
    except (TypeError, ValueError) as exc:
        raise ConfigError("client.difference_iou_threshold must be a numeric value") from exc
    if not 0.0 <= client["difference_iou_threshold"] <= 1.0:
        raise ConfigError("client.difference_iou_threshold must be within [0.0, 1.0]")

    tunnel = client.get("ssh_tunnel")
    if isinstance(tunnel, dict):
        tunnel.setdefault("host", "127.0.0.1")
        tunnel.setdefault("port", 22)
        tunnel.setdefault("user", "root")
        tunnel.setdefault("local_port", int(client.get("api_base_url", "http://127.0.0.1:8010").rsplit(":", 1)[-1].rstrip("/")))
        tunnel.setdefault("remote_port", tunnel["local_port"])
    else:
        client["ssh_tunnel"] = None

    return {"client": client, "config_path": str(path)}
