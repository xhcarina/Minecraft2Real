"""Inference helpers: model loading, preprocessing, and forward pass."""

import io

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from models import Generator

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(256),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


@st.cache_resource(show_spinner="Loading model weights…")
def load_generators(checkpoint_path: str):
    """Load G_XY and G_YX from a .pth checkpoint path."""
    states = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    g_xy = Generator(num_res=9).to(DEVICE)
    g_yx = Generator(num_res=9).to(DEVICE)
    g_xy.load_state_dict(states["G_XY"])
    g_yx.load_state_dict(states["G_YX"])
    g_xy.eval()
    g_yx.eval()
    return g_xy, g_yx


def run_inference(generator: nn.Module, pil_image: Image.Image) -> Image.Image:
    """Preprocess → forward pass → denormalize → PIL Image."""
    tensor = PREPROCESS(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = generator(tensor).squeeze(0).cpu()
    # [-1, 1] → [0, 255]
    output = (output.permute(1, 2, 0).numpy() + 1.0) / 2.0
    output = (output * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(output)


def pil_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    """Convert a PIL image to raw bytes in the given format."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()
