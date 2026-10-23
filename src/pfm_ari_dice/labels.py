"""Explicit network crosswalk; exclusions are separate from network merging."""
import numpy as np
import pandas as pd


def load_crosswalk(cfg):
    table = pd.read_csv(cfg["data"]["crosswalk"], keep_default_na=False)
    if list(table.columns) != ["method", "label", "name", "shared_class"]:
        raise ValueError("Invalid crosswalk columns")
    if table.duplicated(["method", "label"]).any() or (table.shared_class.str.strip() == "").any():
        raise ValueError("Duplicate labels or empty shared classes in crosswalk")
    for variant in cfg["variants"]:
        spec = cfg["data"]["maps"][variant]
        rows = table[table.method == spec["method"]]
        excluded = set(rows.loc[rows.shared_class == "EXCLUDE", "label"])
        if excluded != set(spec["ari_exclude"]):
            raise ValueError(f"Crosswalk exclusions disagree with ARI policy for {variant}")
    return table


def validate_names(label_map, spec, crosswalk):
    rows = crosswalk[crosswalk.method == spec["method"]]
    names = dict(zip(rows.label, rows.name))
    if label_map.names != names:
        raise ValueError(f"Label table differs from crosswalk for {spec['id']}")


def common_networks(names_a, names_b, exclude):
    """Label IDs present in both label tables; same ID must mean the same network."""
    labels = sorted((names_a.keys() & names_b.keys()) - set(exclude))
    mismatched = [v for v in labels if names_a[v] != names_b[v]]
    if mismatched:
        raise ValueError(f"Same label IDs name different networks: {mismatched}")
    if not labels:
        raise ValueError("No common network labels for native cross-method Dice")
    return labels


def shared(values, spec, crosswalk):
    rows = crosswalk[crosswalk.method == spec["method"]]
    lookup = dict(zip(rows.label, rows.shared_class))
    if set(np.unique(values)) - lookup.keys():
        raise ValueError("Input labels missing from crosswalk")
    return np.array([lookup[int(v)] for v in values])
