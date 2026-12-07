"""End-to-end smoke test: real checkpoint + real Streamlit UI + shared
InferenceService (CLAUDE.md §8). Skipped if the trained checkpoint artifact
isn't present (not committed to git, per CLAUDE.md §13)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent.parent
CHECKPOINT = ROOT / "artifacts" / "models" / "efficientnet_b0_best.pt"

pytestmark = pytest.mark.skipif(not CHECKPOINT.exists(), reason="requires trained checkpoint artifact")


def test_diagnostic_scanner_predicts_on_sample_image():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    sample_buttons = [b for b in at.button if b.label == "Early Blight"]
    assert sample_buttons, "sample specimen button not found"
    sample_buttons[0].click().run()

    analyze_buttons = [b for b in at.button if b.label == "Analyze Leaf Specimen"]
    assert analyze_buttons and not analyze_buttons[0].disabled
    analyze_buttons[0].click().run()

    assert not at.exception
    result = at.session_state["prediction"]
    assert result["top_prediction"]["class"] == result["top_k"][0]["class"]
