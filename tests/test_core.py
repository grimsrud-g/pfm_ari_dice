from itertools import product
from pathlib import Path
import numpy as np
import nibabel as nib
from nibabel.cifti2.cifti2_axes import BrainModelAxis, LabelAxis
import pytest

from pfm_ari_dice.metrics import network_dice, dice_matrix, paired_ari
from pfm_ari_dice.comparisons import make_pairs
from pfm_ari_dice.io import load_map, assert_aligned
from pfm_ari_dice.config import load_config, resolve_path
from pfm_ari_dice.analysis import run

ROOT = Path(__file__).resolve().parents[1]


def records(variants, subjects=("a", "b", "c", "d", "e")):
    return [dict(map_id=f"{v}:{s}:{c}", variant=v, subject=s, condition=c)
            for v,s,c in product(variants, subjects, ("rest", "task"))]


def test_same_method_pairs():
    cfg = {"design": "same_method"}
    pairs = make_pairs(cfg, records(["tm", "filtered", "unfiltered"]))
    assert len(pairs) == 135
    for _, rows in pairs.groupby("variant_a"):
        assert len(rows) == 45
        assert (rows.comparison == "within").sum() == 5
        assert not rows.loc[rows.comparison == "within", "same_condition"].any()
        counts = rows.loc[rows.comparison == "between", "condition_pair"].value_counts().to_dict()
        assert counts == {"rest–rest": 10, "task–task": 10, "rest–task": 20}
    unordered = [frozenset((r.map_id_a, r.map_id_b)) for r in pairs.itertuples()]
    assert len(set(unordered)) == len(unordered)
    assert all(len(p) == 2 for p in unordered)


def test_cross_method_pairs_reference_orientation():
    cfg = {"design": "cross_method", "reference": "tm"}
    pairs = make_pairs(cfg, records(["filtered", "tm", "unfiltered"]))
    assert len(pairs) == 40
    assert (pairs.variant_a == "tm").all()
    assert (pairs.subject_a == pairs.subject_b).all()
    for _, rows in pairs.groupby(["subject_a", "variant_b"]):
        assert set(zip(rows.condition_a, rows.condition_b)) == set(product(("rest", "task"), repeat=2))


def test_dice_absent_labels_and_background():
    a, b = [1, 1, 0, 2], [1, 0, 2, 2]
    scores, mean = network_dice(a, b, [1, 2, 3])
    np.testing.assert_allclose(scores[:2], [2/3, 2/3])
    assert np.isnan(scores[2])
    assert mean == pytest.approx(2/3)
    scores, mean = network_dice([1, 1], [0, 0], [1, 2])
    assert scores[0] == 0 and np.isnan(scores[1]) and mean == 0


def test_rectangular_dice():
    a, b = [1, 1, 2, 2], [8, 8, 9, 10]
    matrix = dice_matrix(a, b, [1, 2, 3], [8, 9, 10, 11])
    assert matrix.shape == (3, 4)
    np.testing.assert_allclose(matrix[:2, :3], [[1,0,0], [0,2/3,2/3]])
    assert np.isnan(matrix[2,3])
    np.testing.assert_allclose(matrix, dice_matrix(b,a,[8,9,10,11],[1,2,3]).T, equal_nan=True)


def test_ari_invariant_to_ids_and_shared_merging():
    a = np.array([1,1,1,1,2,2])
    b = np.array([7,7,8,8,9,9])
    merged = np.array(["D","D","D","D","V","V"])
    result = paired_ari(a,b,merged,merged,[0],[0])
    assert result['ari_native'] == pytest.approx(4/9)
    assert result['ari_shared'] == 1
    renamed = paired_ari(a*13,b+100,merged,merged,[0],[0])
    assert result == renamed


def test_ari_same_mask_and_exclusions_in_either_map():
    a = np.array([1,1,2,2,4,1,0])
    b = np.array([8,8,9,9,8,0,8])
    merged_a = np.array(['A','A','B','B','X','A','X'])
    merged_b = np.array(['A','A','B','B','A','X','A'])
    result = paired_ari(a,b,merged_a,merged_b,[0,4],[0])
    assert result['n_kept'] == 4
    assert result['ari_native'] == result['ari_shared'] == 1
    assert result['pct_kept'] == pytest.approx(400/7)
    with pytest.raises(ValueError, match='No jointly'):
        paired_ari(a,b,merged_a,merged_b,[0,1,2,4],[0])


def test_negative_ari_and_degenerate_clusters():
    a, b = np.array([1,1,2,2]), np.array([1,2,1,2])
    assert paired_ari(a,b,a,b,[0],[0])['ari_native'] == -.5
    same = np.ones(4, dtype=int)
    assert paired_ari(same,same,same,same,[0],[0])['n_clusters_a_native'] == 1


def cifti(path, left_indices=(0, 1), vals=(1, 2, 1, 2)):
    left = BrainModelAxis.from_surface(left_indices, 4, name='CortexLeft')
    right = BrainModelAxis.from_surface([0, 1], 4, name='CortexRight')
    # Subcortex deliberately precedes cortex; it must be ignored.
    mask = np.ones((1,1,1), dtype=bool)
    sub = BrainModelAxis.from_mask(mask, affine=np.eye(4), name='ThalamusLeft')
    axis = sub + left + right
    labels = LabelAxis(['test'], [{0:('zero',(0,0,0,0)), 1:('one',(1,0,0,1)), 2:('two',(0,1,0,1))}])
    img = nib.Cifti2Image(np.array([[0, *vals]], dtype=float), header=nib.Cifti2Header.from_axes((labels,axis)))
    nib.save(img, path)


def test_cortex_extraction_and_alignment(tmp_path):
    a, b = tmp_path/'a.dlabel.nii', tmp_path/'b.dlabel.nii'
    cifti(a)
    cifti(b, left_indices=(1,0))
    first, second = load_map(a,4), load_map(b,4)
    np.testing.assert_array_equal(first.values, [1,2,1,2])
    with pytest.raises(ValueError, match='vertex'):
        assert_aligned(first,second)
    with pytest.raises(ValueError, match='surface size'):
        load_map(a,5)


@pytest.mark.parametrize('value', [1.5, np.nan, -1])
def test_invalid_labels(tmp_path, value):
    path = tmp_path/'bad.dlabel.nii'
    cifti(path, vals=(value,2,1,2))
    with pytest.raises(ValueError, match='finite nonnegative integers'):
        load_map(path,4)


def test_unresolved_env(monkeypatch):
    monkeypatch.delenv('PFM_MISSING_TEST_VARIABLE', raising=False)
    with pytest.raises(ValueError, match='Unresolved'):
        resolve_path('$PFM_MISSING_TEST_VARIABLE/a', ROOT)


def test_workflow_configs():
    for path in (ROOT/'configs/comparisons').glob('*.toml'):
        cfg = load_config(path)
        assert cfg['data']['conditions'] == ['rest','task']
        assert len(cfg['data']['subjects']) == 5
        assert cfg['output_dir'].is_relative_to(ROOT)


def test_existing_output_is_protected(tmp_path):
    source = ROOT/'configs/comparisons/01_tm_dice.toml'
    text = source.read_text().replace('action = "load"', 'action = "compute"')
    text = text.replace('../datasets/discovery.toml', str(ROOT/'configs/datasets/discovery.toml'))
    text = text.replace('../display.toml', str(ROOT/'configs/display.toml'))
    text = text.replace('../../results/discovery/01_tm_dice', str(tmp_path))
    config = tmp_path/'settings.toml'
    config.write_text(text)
    with pytest.raises(FileExistsError):
        run(config)


def test_common_networks_for_native_cross_dice():
    from pfm_ari_dice.labels import common_networks
    tm = {0: '???', 1: 'Default', 4: 'unlabelled4', 14: 'MTL'}
    infomap_tm = {0: 'Unassigned', 1: 'Default', 14: 'MTL'}
    assert common_networks(tm, infomap_tm, {0}) == [1, 14]
    with pytest.raises(ValueError, match='different networks'):
        common_networks(tm, {1: 'Visual'}, {0})


def test_native_dice_only_for_cross_method_dice(tmp_path):
    source = ROOT/'configs/comparisons/01_tm_dice.toml'
    text = source.read_text() + 'native_dice = true\n'
    text = text.replace('../datasets/discovery.toml', str(ROOT/'configs/datasets/discovery.toml'))
    text = text.replace('../display.toml', str(ROOT/'configs/display.toml'))
    config = tmp_path/'settings.toml'
    config.write_text(text)
    with pytest.raises(ValueError, match='native_dice'):
        load_config(config)
