"""Unique map identities and explicit within/between-subject pair selection."""
from itertools import combinations, product
from pathlib import Path
import pandas as pd


def inventory(cfg):
    rows = []
    for variant, subject, condition in product(cfg["variants"], cfg["data"]["subjects"], cfg["data"]["conditions"]):
        spec = cfg["data"]["maps"][variant]
        path = spec["root"] / spec["pattern"].format(subject=subject, condition=condition)
        rows.append(dict(map_id=f"{variant}:{subject}:{condition}", variant=variant,
                         method=spec["method"], subject=subject, condition=condition,
                         path=str(path), exists=path.is_file()))
    frame = pd.DataFrame(rows)
    if frame.path.duplicated().any():
        raise ValueError("Multiple map identities resolve to the same input file")
    return frame


def make_pairs(cfg, records):
    """No self-pairs, reversed duplicates, or between-subject cross-method pairs."""
    rows = []
    for a, b in combinations(records, 2):
        if cfg["design"] == "same_method":
            if a["variant"] != b["variant"]:
                continue
        else:
            if a["subject"] != b["subject"]:
                continue
            ref = cfg["reference"]
            if (a["variant"] == ref) == (b["variant"] == ref):
                continue
            if b["variant"] == ref:
                a, b = b, a
        row = {f"{key}_{side}": item[key] for side, item in (("a", a), ("b", b))
               for key in ("map_id", "variant", "subject", "condition")}
        row.update(pair_id=f"p{len(rows):04d}",
                   comparison="within" if a["subject"] == b["subject"] else "between",
                   condition_pair="–".join(sorted((a["condition"], b["condition"]))),
                   same_condition=a["condition"] == b["condition"])
        rows.append(row)
    if not rows:
        raise ValueError("No comparisons selected")
    return pd.DataFrame(rows)
