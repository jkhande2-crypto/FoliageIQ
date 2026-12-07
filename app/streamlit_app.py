"""FoliageIQ - PlantCare AI's Streamlit UI (CLAUDE.md §8, master directive
Part B/C). Consumes Phase 10's InferenceService directly - no preprocessing
or model loading duplicated here (CLAUDE.md §8).
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import matplotlib.cm as cm
import numpy as np
import streamlit as st
from PIL import Image

from app.charts import confusion_matrix_figure, per_class_precision_figure, training_curves_figure
from app.components import (
    confidence_bar,
    feature_card,
    inject_base_styles,
    kpi_card,
    status_card,
    unavailable_card,
)
from plantcare.data.class_mapping import load_mapping
from plantcare.guidance.disease_guidance import get_guidance
from plantcare.inference.service import InferenceService

# PLANTCARE_CHECKPOINT lets tests point at a small fixture checkpoint
# instead of the real trained model; the deployed app never sets it, so it
# always serves the real checkpoint.
CHECKPOINT = Path(os.environ.get("PLANTCARE_CHECKPOINT", str(ROOT / "artifacts" / "models" / "efficientnet_b0_best.pt")))
SAMPLES_DIR = ROOT / "app" / "assets" / "samples"
TRAINING_LOG = ROOT / "artifacts" / "reports" / "efficientnet_b0_training_log.json"
MODEL_COMPARISON = ROOT / "artifacts" / "reports" / "model_comparison.json"
FINAL_EVAL = ROOT / "artifacts" / "reports" / "final_test_evaluation.json"
VERSION = "v1.0"

PAGES = ["Diagnostic Scanner", "Supported Crops & Diseases", "How Our Vision Engine Works", "Model Benchmarks"]


@st.cache_resource
def get_service() -> InferenceService:
    return InferenceService(CHECKPOINT)


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def _sample_images() -> dict[str, Path]:
    return {
        "Healthy Leaf": SAMPLES_DIR / "healthy_leaf.jpg",
        "Early Blight": SAMPLES_DIR / "early_blight.jpg",
        "Leaf Spot": SAMPLES_DIR / "leaf_spot.jpg",
    }


def _gradcam_overlay(image: Image.Image, heatmap: np.ndarray, size: int) -> Image.Image:
    colored = cm.jet(heatmap)[:, :, :3]
    base = np.asarray(image.resize((size, size))) / 255.0
    overlay = 0.5 * base + 0.5 * colored
    return Image.fromarray((overlay * 255).astype("uint8"))


def render_sidebar(service: InferenceService) -> str:
    st.sidebar.markdown(
        '<div style="display:flex;align-items:center;gap:8px;">'
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="#234E36">'
        '<path d="M12 2C7 2 3 6 3 12c0 5 4 9 9 10 5-1 9-5 9-10 0-6-4-10-9-10z" opacity="0.15"/>'
        '<path d="M12 21c-4-6-4-11 0-17 4 6 4 11 0 17z" fill="none" stroke="#234E36" stroke-width="1.5"/>'
        '</svg>'
        '<span style="font-size:1.3rem;font-weight:800;color:#234E36;">FoliageIQ</span></div>'
        f'<div style="color:#5B6660;font-size:0.75rem;margin-left:34px;">{VERSION}</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("---")
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**System status**")
    st.sidebar.markdown(
        f"- Model engine: `{service.architecture}` on `{service.device}`\n"
        f"- Input resolution: `{service.image_size}x{service.image_size}`\n"
        f"- Supported classes: `{len(service.class_names)}`"
    )
    return page


def page_diagnostic_scanner(service: InferenceService) -> None:
    st.markdown(
        '<div style="color:#234E36;font-weight:700;font-size:0.8rem;letter-spacing:0.08em;">'
        "AI-POWERED CROP PATHOLOGY</div>",
        unsafe_allow_html=True,
    )
    st.markdown("## Instant Leaf Disease Detection & Field Guidance")
    st.markdown(
        "Upload a leaf photograph - or pick a sample specimen - and FoliageIQ will identify "
        "likely diseases and surface practical field guidance. Built as a decision-support "
        "prototype, not a certified diagnostic system; confirm findings with a local agronomist "
        "before acting on them."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Specimen upload")
        uploaded = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            st.session_state["active_image"] = Image.open(uploaded)

        st.markdown("Or try a sample:")
        sample_cols = st.columns(3)
        for col, (label, path) in zip(sample_cols, _sample_images().items()):
            if col.button(label, use_container_width=True):
                st.session_state["active_image"] = Image.open(path)

        if "active_image" in st.session_state:
            st.image(st.session_state["active_image"], caption="Specimen to analyze", use_container_width=True)

        analyze = st.button("Analyze Leaf Specimen", type="primary", use_container_width=True,
                             disabled="active_image" not in st.session_state)
        gradcam_on = st.checkbox("Show Grad-CAM (influential regions)")
        if analyze:
            image = st.session_state["active_image"]
            st.session_state["prediction"] = service.predict(image)
            st.session_state["explanation"] = service.explain(image) if gradcam_on else None

    with right:
        st.markdown("#### Diagnostic report")
        result = st.session_state.get("prediction")
        if result is None:
            unavailable_card("Upload or select a specimen, then click Analyze.")
            return

        top_class = result["top_prediction"]["class"]
        is_healthy = top_class.endswith("healthy")
        status_card("HEALTHY CROP" if is_healthy else "DISEASE DETECTED", healthy=is_healthy)

        st.markdown(
            f"**Predicted condition:** {top_class}  \n"
            f"**Inference latency:** `{result['preprocessing_ms'] + result['inference_ms']:.1f} ms` "
            f"(preprocessing `{result['preprocessing_ms']:.1f}ms` + inference `{result['inference_ms']:.1f}ms`)"
        )

        st.markdown("**Top 3 predictions**")
        for item in result["top_k"]:
            confidence_bar(item["class"], item["confidence"])

        guidance = get_guidance(top_class)
        st.markdown("**Field guidance**")
        if guidance["status"] == "unavailable":
            unavailable_card(guidance["message"])
        elif guidance["status"] == "healthy":
            st.success(guidance["message"])
            for tip in guidance.get("prevention", []):
                st.markdown(f"- {tip}")
        else:
            st.markdown(f"*{guidance['symptoms']}*")
            st.markdown("Immediate actions:")
            for item in guidance["immediate_actions"]:
                st.markdown(f"- {item}")
            st.markdown("Prevention:")
            for item in guidance["prevention"]:
                st.markdown(f"- {item}")
            st.caption(f"Consult an expert if: {guidance['consult_expert_when']}")
            st.caption(guidance["sources"][0])

        explanation = st.session_state.get("explanation")
        if explanation is not None:
            st.markdown("**Grad-CAM**")
            overlay = _gradcam_overlay(st.session_state["active_image"], explanation["heatmap"], service.image_size)
            st.image(overlay, use_container_width=True)
            st.caption(
                "Highlights image regions that influenced this prediction. Not proof of disease "
                "and does not establish biological causation."
            )


def page_supported_crops(service: InferenceService) -> None:
    st.markdown("## Supported Crops & Diseases")
    st.markdown(f"FoliageIQ currently recognizes **{len(service.class_names)}** classes.")

    mapping = load_mapping()
    by_crop: dict[str, list[tuple[str, str]]] = {}
    for cls in mapping["plantvillage_classes"]:
        guidance = get_guidance(cls)
        crop = guidance.get("crop") or cls.split("___")[0]
        label = "Healthy" if guidance.get("status") == "healthy" else cls.split("___")[-1].replace("_", " ")
        by_crop.setdefault(crop, []).append((label, guidance.get("status", "unknown")))

    for crop in sorted(by_crop):
        with st.expander(f"{crop} ({len(by_crop[crop])} classes)"):
            for label, status in by_crop[crop]:
                st.markdown(f"- {label} ({status})")


def page_vision_engine() -> None:
    st.markdown("## How Our Vision Engine Works")
    cols = st.columns(3)
    with cols[0]:
        feature_card(
            "Image Normalization & Enhancement",
            "Every image is resized, center-cropped to 224x224, and normalized to the exact "
            "statistics the model was trained on - training and inference preprocessing match exactly.",
        )
    with cols[1]:
        feature_card(
            "Deep Convolutional Feature Extraction",
            "EfficientNet-B0, pretrained on ImageNet, with its classifier head replaced and "
            "fine-tuned in two stages (frozen-backbone warmup, then full fine-tune) on PlantVillage.",
        )
    with cols[2]:
        feature_card(
            "Validated Agronomic Dataset",
            "Trained on PlantVillage after an explicit audit (corrupt-file, duplicate, and "
            "dimension checks) with leakage-safe splits, and separately cross-evaluated against "
            "real-world PlantDoc photos to measure the domain gap honestly.",
        )


def page_benchmarks(service: InferenceService) -> None:
    st.markdown("## Model Benchmarks")
    comparison = _load_json(MODEL_COMPARISON)
    eff = comparison.get("efficientnet_b0") if comparison else None

    cols = st.columns(4)
    with cols[0]:
        kpi_card("Validation Accuracy", f"{eff['accuracy']*100:.2f}%" if eff else "unavailable", mono=True)
    with cols[1]:
        kpi_card("Macro F1 (val)", f"{eff['macro_f1']:.3f}" if eff else "unavailable", mono=True)
    with cols[2]:
        kpi_card("Inference Speed", f"{eff['inference_latency_seconds']*1000:.1f} ms" if eff else "unavailable", mono=True)
    with cols[3]:
        kpi_card("Trained Classes", str(len(service.class_names)), mono=True)

    st.caption("Validation-split metrics (not test) - see docs/model_comparison.md and docs/final_evaluation.md for the full breakdown, including the held-out test and PlantDoc cross-dataset results.")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        fig = training_curves_figure(TRAINING_LOG)
        if fig:
            st.pyplot(fig)
        else:
            unavailable_card("Training log not found.")
    with chart_right:
        fig = confusion_matrix_figure(FINAL_EVAL)
        if fig:
            st.pyplot(fig)
        else:
            unavailable_card("Final evaluation report not found.")

    fig = per_class_precision_figure(FINAL_EVAL)
    if fig:
        st.pyplot(fig)
    else:
        unavailable_card("Per-class precision data not found.")


def main() -> None:
    st.set_page_config(page_title="FoliageIQ", layout="wide")
    inject_base_styles()
    service = get_service()
    page = render_sidebar(service)

    if page == "Diagnostic Scanner":
        page_diagnostic_scanner(service)
    elif page == "Supported Crops & Diseases":
        page_supported_crops(service)
    elif page == "How Our Vision Engine Works":
        page_vision_engine()
    elif page == "Model Benchmarks":
        page_benchmarks(service)


if __name__ == "__main__":
    main()
