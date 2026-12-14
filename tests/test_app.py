"""Headless run of the Streamlit demo with the models trained in conftest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_demo_shows_prediction_and_heatmap(models_dir, monkeypatch, tmp_path):
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    text = " ".join(block.value for block in app.markdown)
    assert "defect probability" in text
    assert len(app.get("image")) >= 2  # input + Grad-CAM heatmap
