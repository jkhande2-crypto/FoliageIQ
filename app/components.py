"""Custom HTML/CSS status cards - replaces default st.success/error/warning
banners per the FoliageIQ UI spec (master directive Part D)."""

import streamlit as st

HEALTHY_BG, HEALTHY_TEXT = "#E4F1EA", "#1E5638"
DISEASE_BG, DISEASE_TEXT = "#FAE8E3", "#B54932"
CARD_BG, BORDER = "#FFFFFF", "#E2E0D8"
SECONDARY_TEXT = "#5B6660"


def status_card(label: str, healthy: bool) -> None:
    bg, text = (HEALTHY_BG, HEALTHY_TEXT) if healthy else (DISEASE_BG, DISEASE_TEXT)
    st.markdown(
        f'<div style="background:{bg};color:{text};padding:14px 18px;border-radius:10px;'
        f'font-weight:600;font-size:1.1rem;margin-bottom:12px;">{label}</div>',
        unsafe_allow_html=True,
    )


def kpi_card(title: str, value: str, mono: bool = False) -> None:
    font_family = "'JetBrains Mono', monospace" if mono else "inherit"
    st.markdown(
        f'<div style="background:{CARD_BG};border:1px solid {BORDER};border-radius:12px;'
        f'padding:16px;text-align:center;">'
        f'<div style="color:{SECONDARY_TEXT};font-size:0.8rem;text-transform:uppercase;'
        f'letter-spacing:0.04em;">{title}</div>'
        f'<div style="font-family:{font_family};font-size:1.6rem;font-weight:700;'
        f'color:#18201C;margin-top:4px;">{value}</div></div>',
        unsafe_allow_html=True,
    )


def feature_card(title: str, description: str) -> None:
    st.markdown(
        f'<div style="background:{CARD_BG};border:1px solid {BORDER};border-radius:12px;'
        f'padding:18px;height:100%;">'
        f'<div style="font-weight:700;margin-bottom:6px;">{title}</div>'
        f'<div style="color:{SECONDARY_TEXT};font-size:0.92rem;">{description}</div></div>',
        unsafe_allow_html=True,
    )


def unavailable_card(message: str) -> None:
    st.markdown(
        f'<div style="background:{CARD_BG};border:1px dashed {BORDER};border-radius:10px;'
        f'padding:14px 18px;color:{SECONDARY_TEXT};font-style:italic;">{message}</div>',
        unsafe_allow_html=True,
    )


def confidence_bar(label: str, confidence: float) -> None:
    pct = confidence * 100
    st.markdown(
        f'<div style="margin-bottom:8px;">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.85rem;">'
        f'<span>{label}</span><span style="font-family:\'JetBrains Mono\',monospace;">{pct:.1f}%</span></div>'
        f'<div style="background:{BORDER};border-radius:6px;height:8px;margin-top:3px;">'
        f'<div style="background:#234E36;width:{pct:.1f}%;height:8px;border-radius:6px;"></div></div></div>',
        unsafe_allow_html=True,
    )


def inject_base_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
        html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
        #MainMenu { visibility: hidden; }
        header[data-testid="stHeader"] { background: transparent; }
        footer { visibility: hidden; }
        div[data-testid="stDecoration"] { display: none; }
        .block-container { max-width: 1120px; padding-top: 2rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
