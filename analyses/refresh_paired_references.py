"""Refresh paired figures from saved runs; derive matching within-method references."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pfm_ari_dice.analysis import run
from pfm_ari_dice.references import within_method_references
from pfm_ari_dice import plotting


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def saved_ari_references(cfg, tables):
    sources = {}
    records = []
    for va, vb in tables['summary'][['variant_a', 'variant_b']].drop_duplicates().itertuples(index=False, name=None):
        for variant in (va, vb):
            number = '03' if variant == 'tm' else ('08' if variant.endswith('_tm_labels') else '04')
            config = next((ROOT / 'configs/comparisons').glob(number + '*.toml'))
            source_cfg, source = run(config)
            path = source_cfg['output_dir'] / 'summary.csv'
            sources[str(path)] = digest(path)
            current_inputs = tables['inputs'].query('variant == @variant').set_index('map_id').sha256
            old_inputs = source['inputs'].set_index('map_id').sha256.reindex(current_inputs.index)
            assert current_inputs.equals(old_inputs), 'Reference input hashes do not match'
            frame = source['summary']
            frame = frame[(frame.variant_a == variant) & (frame.variant_b == variant) &
                          (frame.subject_a == frame.subject_b) & (frame.condition_a != frame.condition_b) &
                          frame.subject_a.isin(cfg['data']['subjects'])]
            assert set(frame.subject_a) == set(cfg['data']['subjects']) and not frame.subject_a.duplicated().any()
            for row in frame.itertuples():
                assert {row.condition_a, row.condition_b} == set(cfg['data']['conditions'])
                for score in ('ari_native', 'ari_shared'):
                    records.append(dict(variant_a=va, variant_b=vb, variant=variant, subject=row.subject_a,
                                        condition_a=row.condition_a, condition_b=row.condition_b,
                                        score=score, value=getattr(row, score)))
    return pd.DataFrame(records), sources


def refresh():
    for number in ('05', '06', '09', '10'):
        config = next((ROOT / 'configs/comparisons').glob(number + '*.toml'))
        cfg, tables = run(config)
        assert cfg['action'] == 'load'
        out = cfg['output_dir']; figures = out / 'figures'
        protected = list(out.glob('*.csv')) + [out / 'provenance.json'] + list((out / 'settings').iterdir())
        protected += [p for p in figures.glob('*.png') if not p.name.endswith('_paired_subjects.png')]
        before = {str(p): digest(p) for p in protected}
        if cfg['metric'] == 'ari':
            refs, sources = saved_ari_references(cfg, tables)
        else:
            refs = within_method_references(cfg, tables)
            sources = {str(out / 'inputs.csv'): digest(out / 'inputs.csv')}
            # Native Dice must reproduce saved within-method network scores over
            # the 15 labels common to TM and TM-labeled Infomap.
            if cfg.get('native_dice'):
                for variant, part in refs[refs.score == 'mean_dice_native'].groupby('variant'):
                    source_num = '01' if variant == 'tm' else '07'
                    source_cfg, saved = run(next((ROOT / 'configs/comparisons').glob(source_num + '*.toml')))
                    sources[str(source_cfg['output_dir'] / 'networks.csv')] = digest(source_cfg['output_dir'] / 'networks.csv')
                    summary = saved['summary']
                    summary = summary[(summary.variant_a == variant) & (summary.subject_a == summary.subject_b) &
                                      (summary.condition_a != summary.condition_b)]
                    networks = saved['networks'].merge(summary[['pair_id', 'subject_a']], on='pair_id')
                    expected = networks[~networks.network.isin(['unlabelled4', 'unlabelled6', 'unlabelled17'])].groupby('subject_a').dice.mean()
                    for row in part.itertuples():
                        np.testing.assert_allclose(row.value, expected[row.subject], atol=1e-12)
        tables['within_method_references'] = refs
        save = plotting._save
        def verify_save(fig, directory, name, dpi):
            score = name.removeprefix('cross_method_').removesuffix('_paired_subjects')
            groups = list(tables['summary'].groupby(['variant_a', 'variant_b'], sort=False))
            for ax, ((va, vb), frame) in zip(fig.axes, groups):
                assert len(ax.lines) == 7
                for line, variant in zip(ax.lines[-2:], (va, vb)):
                    values = refs[(refs.variant_a == va) & (refs.variant_b == vb) & (refs.variant == variant) & (refs.score == score)]
                    assert len(values) == values.subject.nunique() == 5
                    np.testing.assert_allclose(line.get_ydata(), values.value.mean())
                keys = [(a,b) for a in cfg['data']['conditions'] for b in cfg['data']['conditions']]
                for line, subject in zip(ax.lines[:5], cfg['data']['subjects']):
                    expected = frame[frame.subject_a == subject].set_index(['condition_a','condition_b'])[score].reindex(keys)
                    np.testing.assert_allclose(line.get_ydata(), expected, equal_nan=True)
            save(fig, directory, name, dpi)
        plotting._save = verify_save
        try:
            plotting.plot_cross_method_pairs(cfg, tables)
        finally:
            plotting._save = save
        assert all(digest(Path(p)) == sha for p, sha in before.items())
        (figures / 'paired_plot_provenance.json').write_text(json.dumps(dict(
            note='Within-subject rest-task references: subject mean of matched native/shared scores; native Dice uses 15 common networks.',
            sources=sources, cross_method_summary_sha256=digest(out / 'summary.csv'),
            reference_sha256=digest(figures / 'within_method_references.csv'),
            source_hashes={name: digest(ROOT / 'src/pfm_ari_dice' / name) for name in ('plotting.py','references.py')},
            display=cfg['plotting']), indent=2) + '\n')
        print(config.stem, 'updated and validated; other figures and original tables unchanged', flush=True)


if __name__ == '__main__':
    refresh()
