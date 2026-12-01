"""Local Streamlit interface for the synthetic RGB reconstruction baseline."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.data.clouds import make_synthetic_clouds
from src.data.dataset import pil_to_tensor
from src.models.unet import UNetReconstructor


PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_ROOT / "outputs" / "eurosat_15_epoch_run" / "checkpoints" / "best.pt"


@st.cache_resource(show_spinner="Loading the trained CPU model…")
def load_model(checkpoint_path: str) -> tuple[UNetReconstructor, int]:
    """Load and cache the checkpoint model on CPU for this Streamlit session."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = UNetReconstructor(base_channels=checkpoint.get("base_channels", 16))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, int(checkpoint.get("image_size", 64))


def tensor_to_rgb_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray(np.uint8(np.round(array * 255.0)), mode="RGB")


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def run_reconstruction(image_bytes: bytes, seed: int) -> dict[str, object]:
    """Create one synthetic cloudy input and reconstruct it with the checkpoint."""
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {CHECKPOINT_PATH}")

    model, image_size = load_model(str(CHECKPOINT_PATH))
    with Image.open(BytesIO(image_bytes)) as uploaded:
        original = uploaded.convert("RGB")
    model_input = original.resize(
        (image_size, image_size), Image.Resampling.BICUBIC
    )
    cloudy, mask, clean_target = make_synthetic_clouds(
        model_input,
        rng=np.random.default_rng(seed),
    )
    cloudy_tensor = pil_to_tensor(cloudy).unsqueeze(0)
    with torch.inference_mode():
        reconstructed_tensor = model(cloudy_tensor)[0]
    reconstructed = tensor_to_rgb_image(reconstructed_tensor)

    return {
        "original": original,
        "cloudy": cloudy,
        "mask": mask,
        "reconstruction": reconstructed,
        "clean_target": clean_target,
        "image_size": image_size,
        "reconstruction_png": image_to_png_bytes(reconstructed),
    }


def main() -> None:
    st.set_page_config(
        page_title="Synthetic Cloud Reconstruction Demo",
        page_icon="☁️",
        layout="wide",
    )
    st.title("Synthetic Cloud Reconstruction")
    st.caption("Preliminary RGB prototype · CPU inference · 64×64 model input")
    st.info(
        "This demonstration adds **synthetic clouds** to an uploaded RGB image and "
        "runs a U-Net trained on synthetic corruptions of EuroSAT Sentinel-2 RGB images. "
        "It is not verified real-cloud removal and is not LISS-IV reconstruction."
    )

    uploaded_file = st.file_uploader(
        "Upload a normal RGB image",
        type=("png", "jpg", "jpeg", "bmp", "webp"),
        help="The model resizes a copy to the checkpoint's 64×64 training size.",
    )

    if uploaded_file is None:
        st.markdown(
            "Upload an image to preview it, choose a cloud seed, and run the "
            "reconstruction only when you press the button."
        )
        st.markdown("**Experiment limitations**")
        st.markdown(
            "- The cloud pattern is synthetic and simplified.\n"
            "- The model was trained for 15 epochs on a 100-image EuroSAT RGB subset.\n"
            "- Input is resized to a 64×64 square, which can change its aspect ratio.\n"
            "- The output is an experimental RGB reconstruction, not evidence of "
            "recovered real-world or LISS-IV surface detail."
        )
        return

    image_bytes = uploaded_file.getvalue()
    fingerprint = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state.get("demo_fingerprint") != fingerprint:
        st.session_state.pop("demo_result", None)
        st.session_state["demo_fingerprint"] = fingerprint

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            original_preview = image.convert("RGB").copy()
    except Exception as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        return

    seed = st.number_input(
        "Synthetic cloud seed",
        min_value=0,
        max_value=2_147_483_647,
        value=123,
        step=1,
        help="Use the same seed to reproduce the same synthetic cloud pattern.",
    )
    run_clicked = st.button("Generate clouds and reconstruct", type="primary")
    if run_clicked:
        try:
            with st.spinner("Generating the synthetic pair and running CPU inference…"):
                st.session_state["demo_result"] = run_reconstruction(
                    image_bytes,
                    int(seed),
                )
        except Exception as exc:
            st.error(f"Reconstruction failed: {exc}")

    result = st.session_state.get("demo_result")
    if result is None:
        st.image(original_preview, caption="Uploaded original", width="stretch")
        return

    st.subheader("Reconstruction result")
    columns = st.columns(4)
    columns[0].image(result["original"], caption="Uploaded original", width="stretch")
    columns[1].image(result["cloudy"], caption="Synthetic cloudy image", width="stretch")
    columns[2].image(result["mask"], caption="Synthetic cloud mask", width="stretch")
    columns[3].image(result["reconstruction"], caption="U-Net reconstruction", width="stretch")
    st.caption(
        f"Inference ran on CPU. A copy of the upload was resized to "
        f"{result['image_size']}×{result['image_size']} pixels for the model."
    )
    stem = Path(uploaded_file.name).stem or "reconstruction"
    st.download_button(
        "Download reconstruction (PNG)",
        data=result["reconstruction_png"],
        file_name=f"{stem}_synthetic_reconstruction.png",
        mime="image/png",
    )

    with st.expander("About this experiment and its limitations"):
        st.write(
            "The checkpoint is a small U-Net trained on clean EuroSAT Sentinel-2 RGB "
            "chips with software-generated cloud overlays. The uploaded image is treated "
            "as a clean source, synthetically corrupted, and reconstructed. The synthetic "
            "clouds are not a physical atmospheric model, and the output does not establish "
            "real-cloud removal quality. EuroSAT is not LISS-IV imagery; this prototype "
            "has not been validated on LISS-IV data."
        )


if __name__ == "__main__":
    main()
