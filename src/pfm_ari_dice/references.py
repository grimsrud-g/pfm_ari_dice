"""Within-subject, cross-condition references for cross-method figures."""
import numpy as np
import pandas as pd

from .io import load_map, assert_aligned
from .labels import load_crosswalk, validate_names, shared, common_networks
from .metrics import network_dice, paired_ari


def within_method_references(cfg, tables):
    """Score each subject's two conditions using the plotted network definitions.

    Input hashes must match the saved cross-method run. Native Dice uses the
    networks common to both methods, just as the cross-method native score does.
    Shared Dice is recomputed after merging; native Dice cannot be averaged to
    recover Dice of merged classes. Each subject contributes one reference score.
    """
    crosswalk = load_crosswalk(cfg)
    classes = list(dict.fromkeys(crosswalk.loc[crosswalk.shared_class != "EXCLUDE", "shared_class"]))
    maps, merged = {}, {}
    for row in tables["inputs"].itertuples():
        item = load_map(row.path, cfg["data"]["surface_vertices"])
        if item.sha256 != row.sha256:
            raise ValueError(f"Input changed since saved run: {row.path}")
        spec = cfg["data"]["maps"][row.variant]
        validate_names(item, spec, crosswalk)
        key = (row.variant, row.subject, row.condition)
        maps[key] = item
        merged[key] = shared(item.values, spec, crosswalk)
    records = []
    ca, cb = cfg["data"]["conditions"]
    for va, vb in tables["summary"][["variant_a", "variant_b"]].drop_duplicates().itertuples(index=False, name=None):
        for subject in cfg["data"]["subjects"]:
            native_labels = None
            if cfg.get("native_dice"):
                sa, sb = (cfg["data"]["maps"][v] for v in (va, vb))
                native_labels = common_networks(maps[(va, subject, ca)].names,
                                               maps[(vb, subject, ca)].names,
                                               set(sa["dice_exclude"]) | set(sb["dice_exclude"]))
            for variant in (va, vb):
                ka, kb = (variant, subject, ca), (variant, subject, cb)
                a, b = maps[ka], maps[kb]
                assert_aligned(a, b)
                spec = cfg["data"]["maps"][variant]
                if cfg["metric"] == "ari":
                    result = paired_ari(a.values, b.values, merged[ka], merged[kb],
                                        spec["ari_exclude"], spec["ari_exclude"])
                    scores = {k: result[k] for k in ("ari_native", "ari_shared")}
                else:
                    scores = {"mean_dice": network_dice(merged[ka], merged[kb], classes)[1]}
                    if native_labels is not None:
                        scores["mean_dice_native"] = network_dice(a.values, b.values, native_labels)[1]
                for score, value in scores.items():
                    if not np.isfinite(value):
                        raise ValueError(f"Undefined reference: {variant}, {subject}, {score}")
                    records.append(dict(variant_a=va, variant_b=vb, variant=variant,
                                        subject=subject, condition_a=ca, condition_b=cb,
                                        score=score, value=value))
    return pd.DataFrame(records)
