"""Run a configured comparison and save auditable tables and figures."""
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import json
import platform
import shutil
import sys
import numpy as np
import pandas as pd

from .comparisons import inventory, make_pairs
from .config import load_config
from .io import load_map, assert_aligned, file_hash
from .labels import load_crosswalk, validate_names, shared, common_networks
from .metrics import network_dice, dice_matrix, paired_ari


def check(cfg):
    inputs = inventory(cfg)
    if not inputs.exists.all():
        raise FileNotFoundError("Missing inputs:\n" + inputs.loc[~inputs.exists].to_string(index=False))
    pairs = make_pairs(cfg, inputs.to_dict("records"))
    load_crosswalk(cfg)
    return inputs, pairs


def compute(cfg):
    inputs, pairs = check(cfg)
    crosswalk = load_crosswalk(cfg)
    maps, shared_maps = {}, {}
    first = None
    for row in inputs.itertuples():
        label_map = load_map(row.path, cfg["data"]["surface_vertices"])
        spec = cfg["data"]["maps"][row.variant]
        validate_names(label_map, spec, crosswalk)
        if first is not None:
            assert_aligned(first, label_map)
        first = label_map
        maps[row.map_id] = label_map
        shared_maps[row.map_id] = shared(label_map.values, spec, crosswalk)
    inputs["sha256"] = [maps[k].sha256 for k in inputs.map_id]
    summaries, networks, matrices = [], [], []
    for pair in pairs.to_dict("records"):
        a, b = (maps[pair[f"map_id_{side}"]] for side in ("a", "b"))
        sa, sb = (cfg["data"]["maps"][pair[f"variant_{side}"]] for side in ("a", "b"))
        aa, bb = (shared_maps[pair[f"map_id_{side}"]] for side in ("a", "b"))
        eligible_a = ~np.isin(a.values, sa["ari_exclude"])
        eligible_b = ~np.isin(b.values, sb["ari_exclude"])
        result = dict(pair, n_cortex=len(a.values), n_eligible_a=int(eligible_a.sum()),
                      n_eligible_b=int(eligible_b.sum()),
                      n_joint_eligible=int((eligible_a & eligible_b).sum()))
        if cfg["metric"] == "ari":
            result.update(paired_ari(a.values, b.values, aa, bb, sa["ari_exclude"], sb["ari_exclude"]))
        else:
            if cfg["design"] == "same_method":
                labels = sorted((a.names.keys() | b.names.keys()) - set(sa["dice_exclude"]))
                names = [a.names.get(v, b.names.get(v)) for v in labels]
                scores, mean = network_dice(a.values, b.values, labels)
                mode = "native"
            else:
                labels = list(dict.fromkeys(crosswalk.loc[crosswalk.shared_class != "EXCLUDE", "shared_class"]))
                names = labels
                scores, mean = network_dice(aa, bb, labels)
                mode = "shared"
                la = [v for v in sorted(a.names) if v not in sa["ari_exclude"]]
                lb = [v for v in sorted(b.names) if v not in sb["ari_exclude"]]
                matrix = dice_matrix(a.values, b.values, la, lb)
                for i, x in enumerate(la):
                    for j, y in enumerate(lb):
                        matrices.append(dict(pair_id=pair["pair_id"], label_a=x, label_b=y,
                                             network_a=a.names[x], network_b=b.names[y], dice=matrix[i, j]))
                if cfg.get("native_dice"):
                    # Same-name Dice only where both label tables define the network.
                    common = common_networks(a.names, b.names, set(sa["dice_exclude"]) | set(sb["dice_exclude"]))
                    native, native_mean = network_dice(a.values, b.values, common)
                    result.update(mean_dice_native=native_mean, n_networks_native=int(np.isfinite(native).sum()))
                    for label, score in zip(common, native):
                        networks.append(dict(pair_id=pair["pair_id"], label=label, network=a.names[label],
                                             dice=score, dice_mode="native"))
            result.update(mean_dice=mean, n_networks=int(np.isfinite(scores).sum()), dice_mode=mode,
                          dice_domain="full_aligned_cortex")
            for label, name, score in zip(labels, names, scores):
                networks.append(dict(pair_id=pair["pair_id"], label=label, network=name, dice=score, dice_mode=mode))
        summaries.append(result)
    return {"inputs": inputs, "pairs": pairs, "summary": pd.DataFrame(summaries),
            "networks": pd.DataFrame(networks, columns=["pair_id", "label", "network", "dice", "dice_mode"]),
            "matrices": pd.DataFrame(matrices, columns=["pair_id", "label_a", "label_b", "network_a", "network_b", "dice"])}


def run(config_path):
    """Single config entry point for CLI and notebooks. Existing runs never overwrite."""
    cfg = load_config(config_path)
    action = cfg.get("action", "compute")
    if action == "check":
        inputs, pairs = check(cfg)
        return cfg, {"inputs": inputs, "pairs": pairs}
    output = cfg["output_dir"]
    if action == "load":
        if not (output / "COMPLETE").is_file():
            raise ValueError(f"Not a completed run: {output}")
        provenance = json.loads((output / "provenance.json").read_text())
        # Loading is explicitly a review of saved results, never a fresh computation.
        return cfg, {key: pd.read_csv(output / f"{key}.csv")
                     for key in ("inputs", "pairs", "summary", "networks", "matrices")} | {"provenance": provenance}
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Set action='load' to review, or choose a new output_dir.")
    tables = compute(cfg)
    output.mkdir(parents=True, exist_ok=False)
    for key, frame in tables.items():
        frame.to_csv(output / f"{key}.csv", index=False)
    snapshot = output / "settings"
    snapshot.mkdir()
    for key, source in {"comparison.toml": cfg["source"], "dataset.toml": cfg["dataset"],
                        "display.toml": cfg["display"], "network_matching.csv": cfg["data"]["crosswalk"]}.items():
        shutil.copyfile(source, snapshot / key)
    provenance = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                      python=platform.python_version(), executable=sys.executable,
                      versions={p: version(p) for p in ("numpy", "pandas", "nibabel", "matplotlib", "scikit-learn")},
                      crosswalk_sha256=file_hash(cfg["data"]["crosswalk"]),
                      source_hashes={p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
                      resolved_config=cfg,
                      definitions={"scope": "bilateral cortex; equal vertex weights",
                                   "ari": "native and shared on identical pairwise eligible vertices",
                                   "dice": "full aligned cortex; each network keeps its extent even if other map is unassigned",
                                   "native_cross_dice": "same-ID networks defined in both label tables, minus both dice_exclude sets",
                                   "absent_both": "NaN, omitted from macro mean", "absent_one": 0,
                                   "inference": "descriptive; pairwise scores are not independent observations"})
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")
    from .plotting import plot_results
    plot_results(cfg, tables)
    (output / "COMPLETE").write_text("Tables and figures completed.\n")
    return cfg, tables
