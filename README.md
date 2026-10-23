# pfm_ari_dice

Compare cortical Precision Functional Mapping (PFM) network maps using per-network Dice and adjusted Rand index (ARI). Analyses use five discovery subjects (`s03`, `s10`, `s19`, `s29`, `s43`), rest and task, and five map variants: Template Matching (TM), Infomap filtered + dilated, and Infomap unfiltered **network labels** (not original community IDs), plus the same two Infomap community maps labeled with the TM templates (`*_tm_labels`, method `InfomapTM`).

All analyses concatenate the left and right cortical vertices and compute one bilateral score. They do not average hemisphere scores. No subcortex, split halves, residuals, individual tasks, or hemisphere-specific analyses are included.

## Start here

Use a Sherlock compute allocation or an existing compute notebook session. The existing environment already contains the dependencies; no new environment or installation is needed:

```bash
ml devel uv/0.10.8
source "$GROUP_HOME/grimsrud/envs/pypfm/bin/activate"
# Run from pfm_ari_dice/
uv run --active --no-sync --offline python run.py --config configs/comparisons/01_tm_dice.toml
```

`--active` selects the activated environment; `--no-sync` prevents package changes. `--offline` also prevents downloads. This was verified to use `$GROUP_HOME/grimsrud/envs/pypfm/bin/python3`. The local `run.py` imports `src/` directly, so this package does not need to be installed into the existing environment. Direct execution with that environment's Python works too.

For notebooks, select **pypfm (group env)** and open a notebook in `analyses/`. Run all cells from either the project root or `analyses/`. The only analysis input in each notebook is its config path. The existing kernel is sufficient; no Jupyter server or new kernel needs to be installed.

The supplied configs use `action = "load"` to review the completed, validated discovery runs. To compute a new run, set `action = "compute"` and choose a new `output_dir`.

Before rerunning a completed analysis, set `action = "load"` in its comparison config to review saved results, or choose a new `output_dir` to compute again. Existing output directories are protected. `action = "check"` checks paths, crosswalk consistency, and pair counts without reading map arrays or writing outputs. Anatomical and label validation occurs during computation.

The supplied output paths are under this checkout's ignored `results/discovery/` directory. Change `output_dir` in the config to use another destination.

## Workflows

Each comparison config has a matching notebook. All paths below are relative to this repository.

| Notebook in `analyses/` | Config in `configs/comparisons/` | Scores | Pairs |
| --- | --- | --- | ---: |
| `01_tm_dice.ipynb` | `01_tm_dice.toml` | Native per-network Dice and macro mean | 45 |
| `02_infomap_dice.ipynb` | `02_infomap_dice.toml` | Native Dice, separately for each Infomap variant | 90 |
| `03_tm_ari.ipynb` | `03_tm_ari.toml` | Native and shared-class ARI | 45 |
| `04_infomap_ari.ipynb` | `04_infomap_ari.toml` | Native and shared-class ARI, separately for each Infomap variant | 90 |
| `05_tm_vs_infomap_ari.ipynb` | `05_tm_vs_infomap_ari.toml` | Native and shared-class ARI against each Infomap variant | 40 |
| `06_tm_vs_infomap_dice.ipynb` | `06_tm_vs_infomap_dice.toml` | Shared-class Dice and rectangular native network-overlap matrices | 40 |
| `07_infomap_tm_labels_dice.ipynb` | `07_infomap_tm_labels_dice.toml` | As 02, for each TM-labeled Infomap variant | 90 |
| `08_infomap_tm_labels_ari.ipynb` | `08_infomap_tm_labels_ari.toml` | As 04, for each TM-labeled Infomap variant | 90 |
| `09_tm_vs_infomap_tm_labels_ari.ipynb` | `09_tm_vs_infomap_tm_labels_ari.toml` | As 05, against each TM-labeled Infomap variant | 40 |
| `10_tm_vs_infomap_tm_labels_dice.ipynb` | `10_tm_vs_infomap_tm_labels_dice.toml` | As 06, plus same-name native Dice (`native_dice = true`) | 40 |

Within each method variant there are **5 within-subject rest–task pairs**, plus **40 between-subject pairs**: 10 rest–rest, 10 task–task, and 20 cross-condition. The two cross-condition orientations refer to distinct maps and are both retained. No self-pairs or reversed duplicates are generated.

For each TM–Infomap variant pairing there are **20 within-subject comparisons**: five subjects × (rest–rest, rest–task, task–rest, task–task). TM is always map A. There are no between-subject cross-method comparisons or filtered-versus-unfiltered comparisons in this initial design.

## Folder organization

```text
configs/
  datasets/discovery.toml     subjects, conditions, map paths, exclusions, surface size
  comparisons/*.toml         analysis design, variants, action, output directory
  display.toml               plot settings, colors, network order and short names
  network_matching.csv       explicit native-to-shared network crosswalk
src/pfm_ari_dice/
  config.py                  TOML loading and path resolution
  comparisons.py             map inventory and pair selection
  io.py                      cortical CIFTI loading, anatomical checks, input hashes
  labels.py                  crosswalk validation and merging
  metrics.py                 reusable array-based Dice and ARI functions
  analysis.py                configured computation, outputs and provenance
  plotting.py                descriptive figures
  __main__.py                config-only command-line interface
analyses/                    six short workflow notebooks
tests/                      synthetic scientific and workflow checks
run.py                       local launcher; no package installation needed
pyproject.toml               Python package dependencies and metadata
```

Analysis entry points take a config path. Reusable metric functions accept arrays so they can be tested and reused without filesystem dependencies. Python modules contain no dataset paths.

## Configuration

Edit `configs/datasets/discovery.toml` to change input roots or filename templates. Templates use `{subject}` and `{condition}`. Environment variables such as `$OAK` are expanded; unresolved variables cause an error. Relative paths resolve against the file declaring them, independent of the process working directory.

Comparison configs refer to one dataset config and one display config. They select `metric = "dice"` or `"ari"`, and `design = "same_method"` or `"cross_method"`. Cross-method configs name a reference variant. The current design requires two conditions. To change subjects, edit the dataset config; the pair counts update automatically.

The CIFTI loader requires a single-map `.dlabel.nii`, selects both cortical structures explicitly, and checks surface size and ordered vertex identities across every selected input. Equal array lengths alone are insufficient. Labels must be finite nonnegative integers, and each label table must agree with the configured crosswalk. TM's `.dlabel.nii` is used directly; its scalar companion and anatomical rendering surfaces are unnecessary for these metrics.

## Metric definitions and interpretation

### Dice

For network A and network B, Dice is `2 * |A ∩ B| / (|A| + |B|)`. Vertices are weighted equally. The anatomical domain is the full aligned cortex represented by the CIFTIs. A network's extent remains in the denominator even where the other map has an unassigned or excluded label. There is no joint eligible-vertex restriction for Dice.

Same-method Dice compares the same named network across maps. The config excludes label 0 and preserves the historical TM treatment of `unlabelled4`. Other labels absent in both maps are undefined (`NaN`); a label present in only one scores zero. `mean_dice` is the unweighted mean over defined per-network scores, and `n_networks` records its denominator. Thus the contributing network set can vary between pairs; consult `networks.csv` as well as the mean.

Cross-method **shared Dice** first merges each map's labels using `network_matching.csv`. Labels marked `EXCLUDE` are not scored, but do not remove the other map's network extent. The score measures overlap of the explicitly chosen broader classes.

Cross-method **native network matrices** score every retained TM network against every retained Infomap network. Different numbers and names of networks are allowed. No best-match assignment, optimization, or matrix-wide mean is used. This descriptive approach is inspired by the network correspondence matrices in [Kong et al. (2025)](https://www.nature.com/articles/s41467-025-58176-9). Spin tests and toolbox integration are deferred.

Cross-method **native Dice** (`native_dice = true`, used by analysis 10) compares same-ID networks defined in both label tables, minus both maps' `dice_exclude`. It requires identical names for shared IDs. TM vs `InfomapTM` therefore scores 15 networks; TM's `unlabelled4/6/17` have no counterpart and are not scored. A network present in both tables but absent from one map (e.g. MTL in some InfomapTM maps) scores zero. Results appear as `mean_dice_native`/`n_networks_native` in `summary.csv` and as `dice_mode = "native"` rows in `networks.csv`; `mean_dice` remains the shared-class mean.

### TM-labeled Infomap inputs

The `*_tm_labels` maps (`$OAK/.../analysis/pypfm_xcpd_tmlabels/`) assign each Infomap community a TM network using the TM templates as FC priors (flat spatial prior; see each map's `*_tmlabels_log.json`). They use TM network IDs and names, with label 0 named `Unassigned` and no `unlabelled4/6/17`, so they have their own crosswalk method `InfomapTM` with the same shared classes as TM. The non-dilated `spatialfiltered` variant also exists there but is not analyzed.

### ARI

ARI measures agreement in how vertex pairs are partitioned into clusters, adjusted for chance under its cluster-size model. It is invariant to label renaming and allows unequal numbers of clusters. It can be negative. We use scikit-learn's [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html).

- **Native ARI:** original network partitions on eligible vertices.
- **Shared-class ARI:** partitions after crosswalk merging, on exactly the same eligible vertices.
- **Delta:** shared minus native; this is sensitivity to grouping, not an improvement in accuracy.

The starting exclusions reproduce `tm_vs_infomap`: TM `{0, 4, 6, 17}` and Infomap `{0}`. A vertex is retained only if both maps have eligible labels. This mask is pair-specific. The crosswalk's `EXCLUDE` rows must agree with the config, so label merging cannot silently change eligibility. The retained vertex count/percentage and native/shared cluster counts are saved; empty masks fail clearly. Trivial cluster counts are visible in the table.

The shared classes are inherited analysis choices, not inferred anatomical equivalences. For example, the crosswalk merges TM Temporal Pole, MTL and Parietal Occipital into Default, and Infomap Premotor/DorsalAttentionII into Somatomotor. Both ARI modes retain this crosswalk explicitly for sensitivity analysis.

**Dice and ARI intentionally have different coverage rules.** Their values should not be interpreted as estimates of the same quantity. Coverage counts accompany both. No surface-area weighting is applied.

### Figures and inference

Outputs include subject/condition heatmaps, within/between-subject distributions, per-network Dice heatmaps, paired native/shared ARI scatterplots, and all cross-method native Dice matrices. Figures retain the previous blue/orange within/between colors and TM short names. Grey heatmap cells mean undefined or uncomputed, including self-comparison diagonals. Scores are not imputed or clustered.

Distributions display individual pair scores and medians, with violins where there is variation. Per-network summary heatmaps show means of defined scores; detailed values remain in the CSV. ARI plots include negative values. These are descriptive results: repeated pair scores share subjects, so treating all pairs as independent samples in a significance test would be inappropriate. No inferential p-values are generated.

## Saved outputs

Each run directory contains:

- `inputs.csv`: map identity, resolved path, and SHA-256.
- `pairs.csv`: exact comparison membership and condition/subject identities.
- `summary.csv`: one row per pair with scores and coverage counts.
- `networks.csv`: long-form per-network Dice, including undefined scores; `dice_mode` (native/shared) in runs from 07 onward.
- `matrices.csv`: long-form rectangular native Dice matrices for cross-method Dice.
- `settings/`: copies of comparison, dataset, display, and crosswalk files.
- `provenance.json`: resolved settings, Python interpreter and package versions, source hashes, and metric definitions.
- `figures/*.png` and `COMPLETE` after all tables and figures have been written.

Empty metric-specific CSVs retain their column headers. A failed run does not get a `COMPLETE` marker. `action = "load"` reviews saved results and their original provenance; it does not recompute them under any changed settings.

## Environment and validation

The verified existing environment is Python 3.12.1 with NumPy 2.4.3, pandas 2.3.2, nibabel 5.4.2, matplotlib 3.11.2, scikit-learn 1.7.2, nbformat 5.11.1, ipykernel 7.3.0, and pytest 9.1.1. No packages were installed or updated. No new `uv.lock` is presented as a lock of this pre-existing environment; actual versions are captured with each run. `pyproject.toml` documents the project's dependencies.

See uv's documentation for [`--active` and `--no-sync`](https://docs.astral.sh/uv/reference/cli/#uv-run). Avoid running `uv sync` against the reused environment: that would reconcile its packages to this smaller project's dependencies.

Run the tests in the existing environment:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --active --no-sync --offline python -m pytest -q -p no:capture
```

The pytest options avoid the existing environment's readline/plugin capture issue. Tests exercise pair uniqueness and direction, background/absent-network behavior, rectangular overlap, ARI invariance and merging, negative scores, eligibility, cortical extraction, anatomical mismatches, invalid labels, unresolved variables, and overwrite protection.

The reusable logic was adapted from `../pfm_dice/` and `../tm_vs_infomap/`. Those source folders and their results remain the reference for regression checks; this package does not import either at runtime.

### Validation completed 2026-10-20

- All 14 synthetic tests passed in the existing `pypfm` environment.
- All six notebooks passed nbformat validation and all their code cells executed sequentially against the complete configured dataset: 350 pair rows across the workflows and 80 figures. Notebooks are saved without embedded outputs; the figures and tables remain in `results/discovery/`.
- All 45 TM rest/task Dice pairs reproduced the saved `pfm_dice` results (maximum absolute difference `1.11e-16`).
- All 35 bilateral comparisons shared with the earlier ARI analysis reproduced its native/shared scores, retained-vertex counts, and cluster counts exactly. The new cross-condition cross-method comparisons were additionally checked in the single-subject pilot against the previous calculation.
- Representative subject-pair and rectangular network-overlap figures were visually inspected.

### TM-labeled Infomap analyses added 2026-10-20

- Analyses 07–10 computed against all 30 TM-labeled and TM inputs (260 pair rows); every input passed anatomical alignment and label-table validation.
- 16 synthetic tests passed (adds native cross-method label matching and `native_dice` config validation).
- All code cells of notebooks 07–10 executed sequentially against the saved runs.
- Analyses 01–06 and their results are unchanged; their configs, crosswalk and dataset snapshots remain in each run's `settings/`.

Execution counts/timings and regression checks are recorded in `results/notebook_validation.json` and `results/regression_validation.json`. The configs now default to loading these saved runs; their original computation settings are preserved with each result.
