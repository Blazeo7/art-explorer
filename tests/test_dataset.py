"""Dataset: class labels, the shape generators and reading labels from files."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from gui.models import SHAPES, UNLABELED, Dataset  # noqa: E402


def test_unlabeled_by_default():
    ds = Dataset(np.array([[0.1, 0.2], [0.3, 0.4]]))
    assert ds.labels.tolist() == [UNLABELED, UNLABELED]
    assert not ds.has_labels and ds.classes == () and ds.label_of(0) is None


def test_label_count_must_match():
    with pytest.raises(ValueError):
        Dataset(np.zeros((3, 2)), labels=[0, 1])


def test_negative_labels_mean_unlabeled():
    assert Dataset(np.zeros((2, 2)), labels=[-5, 2]).labels.tolist() == [UNLABELED, 2]


def test_edits_keep_labels_and_uid():
    ds = Dataset(np.array([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]]), labels=[0, 1, 2])
    edited = ds.with_point([0.4, 0.4], 5).without_point(0).with_moved(2, 0)
    assert edited.labels.tolist() == [5, 1, 2] and edited.uid == ds.uid
    assert edited.data[0].tolist() == [0.4, 0.4]
    assert ds.with_point([0.5, 0.5]).labels.tolist()[-1] == UNLABELED
    assert Dataset(np.array([[2.0], [4.0]]), labels=[1, 0]).normalized().labels.tolist() == [1, 0]


def test_labels_are_read_only():
    ds = Dataset(np.zeros((1, 2)), labels=[1])
    with pytest.raises(ValueError):
        ds.labels[0] = 3


@pytest.mark.parametrize("shape", list(SHAPES))
def test_generators_label_every_point(shape):
    ds = Dataset.generate(shape, n_clusters=3, per_cluster=25, seed=4)
    assert ds.is_unit_range() and ds.n_dims == 2
    expected = 2 if shape in ("moons", "checkerboard") else 3
    assert ds.classes == tuple(range(expected))
    assert all(int(np.sum(ds.labels == c)) == 25 for c in ds.classes)


def test_generators_are_reproducible_and_shuffle_with_their_labels():
    a = Dataset.generate("rings", 2, 30, seed=7)
    b = Dataset.generate("rings", 2, 30, seed=7)
    np.testing.assert_array_equal(a.data, b.data)
    np.testing.assert_array_equal(a.labels, b.labels)
    ordered = Dataset.generate("rings", 2, 30, spread=0.0, seed=7, shuffle=False)
    radius = np.linalg.norm(ordered.data - 0.5, axis=1)
    assert (radius[ordered.labels == 0] < radius[ordered.labels == 1].min()).all(), "inner ring is class 0"


def test_blobs_keep_any_dimension():
    ds = Dataset.generate_blobs(n_clusters=2, per_cluster=5, n_dims=4, seed=1)
    assert ds.n_dims == 4 and ds.classes == (0, 1)


def test_unknown_shape():
    with pytest.raises(ValueError):
        Dataset.generate("spirals")


@pytest.mark.parametrize("text, data, labels", [
    ("x,y,label\n0.1,0.2,0\n0.3,0.4,1\n0.5,0.6,?\n", [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], [0, 1, -1]),
    ("class;x;y\n2;0.1;0.2\n5;0.3;0.4\n", [[0.1, 0.2], [0.3, 0.4]], [2, 5]),
    ("0.1 0.2 setosa\n0.3 0.4 virginica\n0.5 0.6 setosa\n", [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], [0, 1, 0]),
    ("x,y,species\n1,2,a\n3,4,b\n", [[1, 2], [3, 4]], [0, 1]),
    ("x,y\n0.1,0.2\n0.3,0.4\n", [[0.1, 0.2], [0.3, 0.4]], [-1, -1]),
    ("# comment\n0.1,0.2\n0.3,0.4\n", [[0.1, 0.2], [0.3, 0.4]], [-1, -1]),
    ("v\n0.1\n0.3\n", [[0.1], [0.3]], [-1, -1]),
])
def test_from_file_reads_labels(tmp_path, text, data, labels):
    path = tmp_path / "data.csv"
    path.write_text(text)
    ds = Dataset.from_file(str(path))
    assert ds.data.tolist() == data and ds.labels.tolist() == labels


def test_from_file_rejects_text_in_features(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("0.1,0.2,0\n0.3,oops,1\n")
    with pytest.raises(ValueError):
        Dataset.from_file(str(path))
