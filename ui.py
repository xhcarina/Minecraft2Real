"""Streamlit UI components for the Minecraft ↔ Real app."""

from pathlib import Path
from typing import Optional, Tuple

import streamlit as st
from PIL import Image
from streamlit_cropper import st_cropper

from inference import DEVICE, pil_to_bytes, run_inference

# ── Locate checkpoints bundled with the app ───────────────────────────────────
REPO_DIR = Path(__file__).parent
BUNDLED_CHECKPOINTS = {
    p.name: p for p in sorted(REPO_DIR.glob("*.pth"))
}


def configure_page() -> None:
    """Set Streamlit page config, title, and caption."""
    st.set_page_config(page_title="Minecraft ↔ Real", page_icon="🎮", layout="wide")
    st.title("Minecraft ↔ Real")
    st.caption("CycleGAN — translate between Minecraft and real landscapes.")


def render_sidebar() -> Tuple[str, str]:
    """Render the sidebar with checkpoint selection and direction toggle.

    Returns
    -------
    ckpt_path : str
        Absolute path to the selected checkpoint file.
    direction : str
        Either ``"Minecraft → Real"`` or ``"Real → Minecraft"``.
    """
    with st.sidebar:
        st.header("⚙️ Setup")

        if BUNDLED_CHECKPOINTS:
            ckpt_name = st.selectbox(
                "Checkpoint",
                options=list(BUNDLED_CHECKPOINTS.keys()),
                index=0,
                help="Pre-trained checkpoints found in the project folder.",
            )
            ckpt_path = str(BUNDLED_CHECKPOINTS[ckpt_name])
        else:
            st.warning("No `.pth` files found in the project folder.")
            st.stop()

        st.divider()
        direction = st.radio(
            "Translation direction",
            ["Minecraft → Real", "Real → Minecraft"],
            index=0,
        )
        st.divider()
        st.markdown(
            "**Model:** CycleGAN  \n"
            "**Input size:** 256 × 256  \n"
            f"**Device:** `{DEVICE}`"
        )

    return ckpt_path, direction


def render_upload_section(direction: str) -> Optional[Image.Image]:
    """Show the file uploader and return the uploaded image (or ``None``).

    Also calls ``st.stop()`` when no image is uploaded yet.
    """
    label = (
        "Minecraft screenshot"
        if direction == "Minecraft → Real"
        else "Real landscape photo"
    )
    uploaded_img = st.file_uploader(
        f"Upload {label}",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
    )

    if uploaded_img is None:
        st.info(f"Upload a {label.lower()} above to translate it.")
        st.stop()

    return uploaded_img


def render_crop_section(
    raw_pil: Image.Image, direction: str, ckpt_name: str, uploaded_img
) -> Image.Image:
    """Handle cropping (auto or manual) and cache invalidation.

    Returns the final ``input_pil`` image ready for inference.
    """
    w, h = raw_pil.size
    is_square = w == h

    domain = "Minecraft" if direction == "Minecraft → Real" else "Real"

    # Clear cached output whenever the source image or checkpoint changes
    img_key = (uploaded_img.name, uploaded_img.size, ckpt_name, direction)
    if st.session_state.get("_img_key") != img_key:
        st.session_state["_img_key"] = img_key
        st.session_state.pop("output_bytes", None)
        st.session_state.pop("output_pil", None)

    if not is_square:
        st.subheader("Crop your image")
        crop_mode = st.radio(
            "Crop mode",
            ["Auto-crop (center square)", "Manual crop"],
            horizontal=True,
        )
        if crop_mode == "Auto-crop (center square)":
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            input_pil = raw_pil.crop((left, top, left + side, top + side))
            st.image(input_pil, caption=f"Auto-cropped {side}×{side}", width=400)
        else:
            st.caption(
                "Drag the box to select a square region, then click Translate."
            )
            input_pil = st_cropper(
                raw_pil,
                realtime_update=True,
                box_color="#00FF88",
                aspect_ratio=(1, 1),
            )
            st.image(
                input_pil,
                caption=f"Cropped preview ({input_pil.size[0]}×{input_pil.size[1]})",
                width=400,
            )
    else:
        input_pil = raw_pil
        col_in, _ = st.columns(2)
        with col_in:
            st.subheader(f"Input ({domain})")
            st.image(input_pil, use_container_width=True)

    return input_pil


def render_translation_button(generator, input_pil: Image.Image) -> None:
    """Show the Translate button and run inference on click."""
    if st.button("Translate", type="primary", use_container_width=True):
        with st.spinner("Translating…"):
            output_pil = run_inference(generator, input_pil)
        st.session_state["output_pil"] = output_pil
        st.session_state["output_bytes"] = pil_to_bytes(output_pil)
        st.session_state["output_input"] = input_pil


def render_result_section(direction: str) -> None:
    """Display the translation result side-by-side with a download button."""
    if "output_pil" not in st.session_state:
        return

    domain = "Minecraft" if direction == "Minecraft → Real" else "Real"
    target = "Real" if direction == "Minecraft → Real" else "Minecraft"

    col_in, col_out = st.columns(2)
    with col_in:
        st.subheader(f"Input ({domain})")
        st.image(st.session_state["output_input"], use_container_width=True)
    with col_out:
        st.subheader(f"Output ({target})")
        st.image(st.session_state["output_pil"], use_container_width=True)

    st.download_button(
        label="⬇️ Download result",
        data=st.session_state["output_bytes"],
        file_name=f"translated_{target.lower()}.png",
        mime="image/png",
    )
