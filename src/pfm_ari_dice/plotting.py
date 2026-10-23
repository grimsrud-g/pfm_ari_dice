"""Descriptive heatmaps and distributions, retaining subject and condition identity."""
from textwrap import fill

import numpy as np
import matplotlib.pyplot as plt


def _save(fig, directory, name, dpi):
    fig.savefig(directory / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _heatmap(values, xlabels, ylabels, title, score, settings, *, xrotation=45):
    # Reserve room for the matrix plus ticks, rather than squeezing both into 4 inches.
    fig, ax = plt.subplots(
        figsize=(max(7, len(xlabels) * .48 + 2), max(5, len(ylabels) * .34 + 2)),
        layout="constrained")
    cmap = plt.get_cmap(settings["cmap"]).copy()
    cmap.set_bad("#dddddd")
    lower = settings["ari_min"] if "ari" in score else 0
    im = ax.imshow(values, vmin=lower, vmax=1, cmap=cmap, aspect="auto")
    ax.set(xticks=range(len(xlabels)), yticks=range(len(ylabels)), title="\n".join(fill(line, width=65) for line in title.splitlines()))
    ax.set_xticklabels(xlabels, rotation=xrotation, fontsize=9,
                       ha="right" if xrotation else "center", rotation_mode="anchor")
    ax.set_yticklabels(ylabels, fontsize=8)
    if values.size <= 120:
        for i, j in np.ndindex(values.shape):
            if np.isfinite(values[i, j]):
                ax.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if values[i,j] > .65 else "black")
    fig.colorbar(im, ax=ax, label=score.replace("_", " "), fraction=.035, pad=.03)
    return fig


def plot_cross_method_pairs(cfg, tables):
    """Show each subject across condition pairs, with one panel per map variant."""
    if cfg["design"] != "cross_method":
        return
    from .references import within_method_references

    references = tables.get("within_method_references")
    if references is None:
        references = within_method_references(cfg, tables)
    settings = cfg["plotting"]
    summary = tables["summary"]
    subjects = cfg["data"]["subjects"]
    conditions = cfg["data"]["conditions"]
    keys = [(a, b) for a in conditions for b in conditions]
    groups = list(summary.groupby(["variant_a", "variant_b"], sort=False))
    scores = ["ari_native", "ari_shared"] if cfg["metric"] == "ari" else ["mean_dice"]
    if "mean_dice_native" in summary:
        scores.append("mean_dice_native")
    titles = {"ari_native": "Native ARI", "ari_shared": "Shared-class ARI",
              "mean_dice": "Mean shared-class Dice", "mean_dice_native": "Mean native Dice"}
    colors = plt.get_cmap("tab10")
    markers = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")
    out = cfg["output_dir"] / "figures"
    out.mkdir(exist_ok=True)
    references.to_csv(out / "within_method_references.csv", index=False)
    for score in scores:
        fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 4.8),
                                 sharey=True, squeeze=False, layout="constrained")
        for ax, ((va, vb), frame) in zip(axes[0], groups):
            if not frame["subject_a"].eq(frame["subject_b"]).all():
                raise ValueError("Paired subject plots require within-subject comparisons")
            for index, subject in enumerate(subjects):
                part = frame.loc[frame.subject_a == subject]
                series = part.set_index(["condition_a", "condition_b"])[score]
                # Reindex explicitly: absent scores break lines instead of joining across gaps.
                values = series.reindex(keys).to_numpy(dtype=float)
                ax.plot(range(len(keys)), values, color=colors(index % 10),
                        marker=markers[index % len(markers)], markersize=6,
                        linewidth=1, alpha=.8, label=subject)
            reference_handles = []
            for variant, label, color, style in ((va, "TM", "#111111", "-"),
                                                  (vb, "Infomap", "#c000a0", "--")):
                values = references.loc[(references.variant_a == va) &
                                        (references.variant_b == vb) &
                                        (references.variant == variant) &
                                        (references.score == score), "value"]
                if len(values) != len(subjects) or not np.isfinite(values).all():
                    raise ValueError(f"Incomplete reference scores for {variant}: {score}")
                mean = values.mean()
                line = ax.axhline(mean, color=color, linestyle=style, linewidth=3,
                                 zorder=4, label=f"{label}: {mean:.3f} (n={len(values)})")
                reference_handles.append(line)
            ax.legend(handles=reference_handles, title="Within-method rest–task mean",
                      loc="lower left", fontsize=8, title_fontsize=9, framealpha=.95)
            names = settings.get("variant_names", {})
            ax.set_title(fill(f"{names.get(va, va)} vs {names.get(vb, vb)}", 42))
            ax.set_xticks(range(len(keys)), [f"{a} / {b}" for a, b in keys], fontsize=9)
            ax.set_xlim(-.2, len(keys) - .8)
            ax.set_ylim(0, 1)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].set_ylabel(titles[score])
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles[:len(subjects)], labels[:len(subjects)], title="Subject", loc="outside right center", frameon=False)
        fig.suptitle(titles[score] + " across condition pairs")
        fig.supxlabel("Condition pair: TM / Infomap (lines connect the same subject)", fontsize=10)
        _save(fig, out, f"cross_method_{score}_paired_subjects", settings["dpi"])


def plot_results(cfg, tables):
    plot_cross_method_pairs(cfg, tables)
    out = cfg["output_dir"] / "figures"
    out.mkdir(exist_ok=True)
    settings = cfg["plotting"]
    summary = tables["summary"]
    scores = ["ari_native", "ari_shared"] if cfg["metric"] == "ari" else ["mean_dice"]
    if "mean_dice_native" in summary:
        scores.append("mean_dice_native")
    subjects, conditions = (cfg["data"][k] for k in ("subjects", "conditions"))
    for (va, vb), frame in summary.groupby(["variant_a", "variant_b"], sort=False):
        group = f"{va}__{vb}"
        variant_names = settings.get("variant_names", {})
        display_group = f"{variant_names.get(va, va)} vs {variant_names.get(vb, vb)}"
        for score in scores:
            if cfg["design"] == "same_method":
                keys = [(s, c) for s in subjects for c in conditions]
                values = np.full((len(keys), len(keys)), np.nan)
                for row in frame.to_dict("records"):
                    i = keys.index((row["subject_a"], row["condition_a"]))
                    j = keys.index((row["subject_b"], row["condition_b"]))
                    values[i, j] = values[j, i] = row[score]
                # Diagonal remains uncomputed (grey), not an invented score.
                labels = [f"{s} / {c}" for s, c in keys]
                fig = _heatmap(values, labels, labels, f"{va}: {score}", score, settings)
            else:
                keys = [(a, b) for a in conditions for b in conditions]
                values = np.full((len(subjects), len(keys)), np.nan)
                for row in frame.to_dict("records"):
                    values[subjects.index(row["subject_a"]), keys.index((row["condition_a"], row["condition_b"]))] = row[score]
                labels = [f"TM: {a}\nIM: {b}" for a, b in keys]
                fig = _heatmap(values, labels, subjects,
                               f"{display_group}\n{score.replace('_', ' ')}", score,
                               settings, xrotation=0)
                fig.axes[0].set_xlabel("TM = template matching; IM = Infomap", labelpad=10)
            _save(fig, out, f"{group}_{score}_heatmap", settings["dpi"])
            fig, ax = plt.subplots(figsize=(8, 4))
            groups = list(frame.groupby(["comparison", "condition_pair"], sort=True))
            for pos, ((comparison, _), part) in enumerate(groups):
                values = part[score].dropna().to_numpy()
                color = settings[f"{comparison}_color"]
                if len(values) > 1 and np.ptp(values) > 0:
                    body = ax.violinplot(values, positions=[pos], showextrema=False)["bodies"][0]
                    body.set_facecolor(color)
                    body.set_alpha(.22)
                jitter = np.linspace(-.12, .12, len(values))
                ax.scatter(pos + jitter, values, s=20, color=color, alpha=.7)
                if len(values):
                    ax.plot([pos-.2, pos+.2], [np.median(values)]*2, color=color, linewidth=2)
            ax.set_xticks(range(len(groups)), [f"{a}\n{b}\nn={len(p)}" for (a,b),p in groups])
            ax.set(ylabel=score.replace("_", " "), title=f"{group} — descriptive pair scores",
                   ylim=(settings["ari_min"] if "ari" in score else 0, 1.02))
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            _save(fig, out, f"{group}_{score}_distribution", settings["dpi"])
        if cfg["metric"] == "ari":
            fig, ax = plt.subplots(figsize=(5, 5))
            for comparison, part in frame.groupby("comparison"):
                ax.scatter(part.ari_native, part.ari_shared, label=comparison,
                           color=settings[f"{comparison}_color"], alpha=.7)
            ax.plot([settings["ari_min"], 1], [settings["ari_min"], 1], "--", color="grey")
            ax.set(xlabel="Native ARI", ylabel="Shared-class ARI", title=group,
                   xlim=(settings["ari_min"], 1), ylim=(settings["ari_min"], 1))
            ax.legend()
            _save(fig, out, f"{group}_native_shared", settings["dpi"])
        else:
            merged = tables["networks"].merge(frame[["pair_id", "comparison", "condition_pair"]], on="pair_id")
            # Early saved runs predate the explicit native/shared mode column.
            if "dice_mode" not in merged:
                merged["dice_mode"] = "shared" if cfg["design"] == "cross_method" else "native"
            for mode, data in merged.groupby("dice_mode", sort=False):
                # Cross-method native Dice is an addition; shared keeps the original figure name.
                suffix = "_native" if cfg["design"] == "cross_method" and mode == "native" else ""
                names = list(dict.fromkeys(data.network))
                order = [n for n in settings["network_order"] if n in names]
                order += [n for n in names if n not in order]
                grouped = data.groupby(["comparison", "condition_pair", "network"], sort=False).dice.mean().unstack("network").reindex(columns=order)
                fig = _heatmap(grouped.to_numpy(), [settings["short_names"].get(n,n) for n in order],
                               [f"{a} / {b}" for a,b in grouped.index], f"{display_group if cfg['design'] == 'cross_method' else va}: mean per-network {mode} Dice", "dice", settings)
                _save(fig, out, f"{group}_per_network{suffix}", settings["dpi"])
    if not tables["matrices"].empty:
        for pair in summary.to_dict("records"):
            data = tables["matrices"][tables["matrices"].pair_id == pair["pair_id"]]
            rows = list(dict.fromkeys(data.network_a))
            cols = list(dict.fromkeys(data.network_b))
            matrix = data.pivot(index="network_a", columns="network_b", values="dice").reindex(index=rows, columns=cols)
            short = settings["short_names"]
            variant = settings.get("variant_names", {}).get(pair["variant_b"], pair["variant_b"])
            fig = _heatmap(matrix.to_numpy(), [short.get(n, n) for n in cols],
                           [short.get(n, n) for n in rows],
                           f"{pair['subject_a']}: TM {pair['condition_a']} / {variant} {pair['condition_b']}",
                           "dice", settings)
            _save(fig, out, f"{pair['pair_id']}_network_overlap", settings["dpi"])
