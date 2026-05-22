from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


PATH_LIKE_SUFFIXES = ("_path", "_dir", "_root", "_csv", "_json", "_yaml", "_pt")


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def dump_config(config: dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    updated = deepcopy(config)
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Override must use key=value format, got: {override}")
        dotted_key, raw_value = override.split("=", 1)
        value = yaml.safe_load(raw_value)
        _set_by_dotted_key(updated, dotted_key, value)
    return updated


def resolve_project_paths(config: Any, project_root: str | Path) -> Any:
    root = Path(project_root).resolve()
    if isinstance(config, dict):
        resolved: dict[str, Any] = {}
        for key, value in config.items():
            if isinstance(value, (dict, list)):
                resolved[key] = resolve_project_paths(value, root)
            elif isinstance(value, str) and key.endswith(PATH_LIKE_SUFFIXES):
                path = Path(value)
                resolved[key] = str(path if path.is_absolute() else (root / path).resolve())
            else:
                resolved[key] = value
        return resolved
    if isinstance(config, list):
        return [resolve_project_paths(item, root) for item in config]
    return config


def _set_by_dotted_key(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cursor = config
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value
