"""Load a single CIFTI dlabel, selecting and checking both cortical surfaces."""
from dataclasses import dataclass
import hashlib
import nibabel as nib
from nibabel.cifti2.cifti2_axes import BrainModelAxis, LabelAxis
import numpy as np

STRUCTURES = ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT")


@dataclass
class LabelMap:
    values: np.ndarray
    layout: tuple
    names: dict
    sha256: str


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_map(path, surface_vertices):
    img = nib.load(path)
    if not isinstance(img, nib.Cifti2Image) or img.ndim != 2 or img.shape[0] != 1:
        raise ValueError(f"Expected single-map CIFTI: {path}")
    labels, axis = (img.header.get_axis(i) for i in (0, 1))
    if not isinstance(labels, LabelAxis) or not isinstance(axis, BrainModelAxis):
        raise ValueError(f"Expected dlabel with BrainModelAxis: {path}")
    layout, arrays = [], []
    raw = np.asarray(img.dataobj)[0]
    for structure in STRUCTURES:
        rows = np.flatnonzero(axis.name == structure)
        if not len(rows) or axis.nvertices[structure] != surface_vertices:
            raise ValueError(f"Missing cortex or wrong surface size: {path}, {structure}")
        vertices = axis.vertex[rows]
        if (vertices < 0).any() or (vertices >= surface_vertices).any() or len(set(vertices)) != len(vertices):
            raise ValueError(f"Invalid/repeated vertex indices: {path}")
        layout.append((surface_vertices, tuple(vertices)))
        arrays.append(raw[rows])
    values = np.concatenate(arrays)
    if not np.isfinite(values).all() or not np.equal(values, np.rint(values)).all() or (values < 0).any():
        raise ValueError(f"Cortical labels must be finite nonnegative integers: {path}")
    names = {int(k): str(v[0]) for k, v in labels.label[0].items()}
    if set(np.unique(values)) - names.keys():
        raise ValueError(f"Observed labels missing from label table: {path}")
    return LabelMap(values.astype(np.int64), tuple(layout), names, file_hash(path))


def assert_aligned(a, b):
    if a.layout != b.layout:
        raise ValueError("Cortical vertex indices/order or surface sizes differ")
