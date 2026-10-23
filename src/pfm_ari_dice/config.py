"""Read explicit TOML settings; relative paths belong to their declaring file."""
from pathlib import Path
import os
import re
import tomllib


def resolve_path(value, parent):
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if re.search(r"\$[A-Za-z_{]", expanded):
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(expanded)
    return (path if path.is_absolute() else parent / path).resolve()


def read_toml(path):
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def load_config(path):
    path = Path(path).resolve()
    cfg = read_toml(path)
    for key in ("name", "dataset", "display", "output_dir", "metric", "design", "variants"):
        if key not in cfg:
            raise ValueError(f"Missing {key} in {path}")
    if cfg["metric"] not in ("dice", "ari") or cfg["design"] not in ("same_method", "cross_method"):
        raise ValueError("Unsupported metric or comparison design")
    if cfg.get("action", "compute") not in ("check", "compute", "load"):
        raise ValueError("action must be check, compute, or load")
    if cfg.get("native_dice") and (cfg["metric"], cfg["design"]) != ("dice", "cross_method"):
        raise ValueError("native_dice applies only to cross-method Dice")
    for key in ("dataset", "display", "output_dir"):
        cfg[key] = resolve_path(cfg[key], path.parent)
    data = read_toml(cfg["dataset"])
    for key in ("subjects", "conditions"):
        if not data[key] or len(data[key]) != len(set(data[key])):
            raise ValueError(f"{key} must be nonempty and unique")
    if len(data["conditions"]) != 2:
        raise ValueError("This workflow requires exactly two conditions")
    maps = {m["id"]: dict(m) for m in data["maps"]}
    if len(maps) != len(data["maps"]):
        raise ValueError("Duplicate map variant IDs")
    if not cfg["variants"] or len(set(cfg["variants"])) != len(cfg["variants"]):
        raise ValueError("variants must be nonempty and unique")
    for variant in cfg["variants"]:
        if variant not in maps:
            raise ValueError(f"Unknown variant: {variant}")
    if cfg["design"] == "cross_method":
        if cfg.get("reference") not in cfg["variants"] or len(cfg["variants"]) < 2:
            raise ValueError("Cross-method design needs a reference and comparison variants")
        method = maps[cfg["reference"]]["method"]
        if any(maps[v]["method"] == method for v in cfg["variants"] if v != cfg["reference"]):
            raise ValueError("Cross-method variants must differ from the reference method")
    for m in maps.values():
        m["root"] = resolve_path(m["root"], cfg["dataset"].parent)
        for key in ("ari_exclude", "dice_exclude"):
            if not m[key] or not all(isinstance(v, int) for v in m[key]):
                raise ValueError(f"{key} must contain integer labels")
    data["maps"] = maps
    data["crosswalk"] = resolve_path(data["crosswalk"], cfg["dataset"].parent)
    cfg.update(source=path, data=data, plotting=read_toml(cfg["display"]))
    return cfg
