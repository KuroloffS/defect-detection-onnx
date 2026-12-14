import numpy as np
from PIL import Image

from defect.data import scan_mvtec, split_dataset
from defect.metrics import classification_metrics, threshold_for_recall
from defect.transforms import IMAGENET_MEAN, IMAGENET_STD, preprocess


def test_scan_finds_good_and_defect_images(data_root):
    frame = scan_mvtec(data_root)
    assert set(frame["defect_type"]) == {"good", "scratch", "spot"}
    assert (frame["label"] == 1).sum() == 30 and (frame["label"] == 0).sum() == 60


def test_split_is_stratified_and_disjoint(data_root):
    train, val, test = split_dataset(scan_mvtec(data_root))
    assert len(train) + len(val) + len(test) == 90
    assert not set(train["path"]) & set(test["path"])
    for part in (train, val, test):
        assert part["label"].nunique() == 2


def test_preprocess_shape_and_normalisation():
    gray = Image.new("RGB", (40, 30), (128, 128, 128))
    x = preprocess(gray, 64)
    assert x.shape == (3, 64, 64) and x.dtype == np.float32
    expected = (128 / 255 - IMAGENET_MEAN) / IMAGENET_STD
    assert np.allclose(x[:, 0, 0], expected, atol=1e-5)


def test_threshold_for_recall_and_metrics():
    y = [0, 0, 0, 1, 1, 1, 1]
    p = [0.1, 0.2, 0.6, 0.4, 0.7, 0.8, 0.9]
    threshold = threshold_for_recall(y, p, target_recall=1.0)
    metrics = classification_metrics(y, p, threshold)
    assert metrics["defect_recall"] == 1.0
    assert metrics["confusion"] == {"tn": 2, "fp": 1, "fn": 0, "tp": 4}
