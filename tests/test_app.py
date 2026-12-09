"""The demo app starts and explains what is missing in an empty project (no data or GPU)."""

import pytest

import murk

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def test_app_shows_clear_messages_when_everything_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(murk, "PROJECT_ROOT", tmp_path)
    at = AppTest.from_file(str(murk.DEFAULT_CONFIG.parents[1] / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    warnings = " ".join(w.value for w in at.warning)
    assert "weights/best.pt" in warnings
    assert "results/breaking_points.csv" in warnings
    assert "test split" in warnings
    assert [r.options for r in at.sidebar.radio] == [["Upload an image"]]
    assert any("Pick a test frame or upload" in i.value for i in at.info)
