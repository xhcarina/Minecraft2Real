"""Minecraft ↔ Real — Streamlit application entry point.

Orchestrates the UI components and inference pipeline.
Run with: ``streamlit run app.py``
"""

import streamlit as st
from PIL import Image

from inference import load_generators
from ui import (
    configure_page,
    render_crop_section,
    render_result_section,
    render_sidebar,
    render_translation_button,
    render_upload_section,
)

# ── Page chrome ───────────────────────────────────────────────────────────────
configure_page()

# ── Sidebar: checkpoint & direction ───────────────────────────────────────────
ckpt_path, direction = render_sidebar()

# ── Load models (cached per checkpoint path) ──────────────────────────────────
g_xy, g_yx = load_generators(ckpt_path)
generator = g_xy if direction == "Minecraft → Real" else g_yx

# ── Image upload ──────────────────────────────────────────────────────────────
uploaded_img = render_upload_section(direction)

raw_pil = Image.open(uploaded_img).convert("RGB")

# ── Crop ──────────────────────────────────────────────────────────────────────
# Extract checkpoint name for cache-key purposes
ckpt_name = ckpt_path.rsplit("/", 1)[-1] if "/" in ckpt_path else ckpt_path
input_pil = render_crop_section(raw_pil, direction, ckpt_name, uploaded_img)

# ── Translate ─────────────────────────────────────────────────────────────────
st.divider()
render_translation_button(generator, input_pil)

# ── Result ────────────────────────────────────────────────────────────────────
render_result_section(direction)
