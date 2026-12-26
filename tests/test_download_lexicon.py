import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pose_format import Pose

from spoken_to_signed.download_lexicon import LEXICON_INDEX, _segment_loader, _segment_span_ms, load_signsuisse

LEXICON = Path(__file__).parent.parent / "assets" / "dummy_lexicon"


def test_lexicon_index_has_segment_columns():
    assert "segment_start" in LEXICON_INDEX
    assert "segment_end" in LEXICON_INDEX


def test_segment_loader_none_without_env(monkeypatch):
    # No SEGMENTATION_MODEL_DIR -> segmentation is skipped (no model, no dependency).
    monkeypatch.delenv("SEGMENTATION_MODEL_DIR", raising=False)
    assert _segment_loader() is None


def test_segment_span_none_without_loader():
    pose = Pose.read((LEXICON / "sgg" / "essen.pose").read_bytes())
    assert _segment_span_ms(pose, None) is None


def test_signsuisse_reuses_holistic_cache(monkeypatch, tmp_path):
    # Stop at the TFDS boundary without installing the dataset or downloading files.
    for module in (
        "sign_language_datasets",
        "sign_language_datasets.datasets",
        "sign_language_datasets.datasets.config",
        "sign_language_datasets.datasets.signsuisse",
        "sign_language_datasets.datasets.signsuisse.signsuisse",
    ):
        monkeypatch.setitem(sys.modules, module, MagicMock())
    tfds = MagicMock()
    tfds.load.side_effect = RuntimeError("interrupted")
    monkeypatch.setitem(sys.modules, "tensorflow_datasets", tfds)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="interrupted"):
            next(load_signsuisse(str(tmp_path)))
        tfds.load.assert_called_once_with(name="sign_suisse/holistic:1.0.0")
        tfds.load.reset_mock()
