"""End-to-end smoke test: real Streamlit UI driven through the real shared
InferenceService (CLAUDE.md §8), using a small deterministic fixture
checkpoint instead of the real trained model - so this test is fast,
reproducible on any machine, and never depends on a local-only artifact.
The deployed app itself never sets PLANTCARE_CHECKPOINT, so production
inference always serves the real trained checkpoint; only this test
overrides it."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from plantcare.models.transfer_learning import build_efficientnet_b0
from plantcare.training.checkpoints import save_checkpoint

ROOT = Path(__file__).resolve().parent.parent.parent


def test_diagnostic_scanner_predicts_on_sample_image(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "fixture_efficientnet_b0.pt"
    model = build_efficientnet_b0(num_classes=3, pretrained=False)
    save_checkpoint(
        checkpoint_path,
        model,
        "efficientnet_b0",
        class_to_idx={"a": 0, "b": 1, "c": 2},
        epoch=1,
        metrics={},
    )
    monkeypatch.setenv("PLANTCARE_CHECKPOINT", str(checkpoint_path))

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
    assert result["model_metadata"]["architecture"] == "efficientnet_b0"
