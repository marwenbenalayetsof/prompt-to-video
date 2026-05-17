"""
PromptToVideo AI - Reusable UI Components
Gradio Blocks components for the PromptToVideo AI interface.
Provides custom styled components with dark theme and neon accents.
"""

import gradio as gr
from config import (
    AVAILABLE_MODELS,
    MODEL_DESCRIPTIONS,
    QUALITY_PRESETS,
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_SEED,
)


# ─── Custom CSS for dark neon theme ──────────────────────────────────────────
DARK_THEME_CSS = """
/* ─── Global Overrides ──────────────────────────────────────── */
.gradio-container {
    background: #0a0a0f !important;
    color: #e0e0e0 !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

/* ─── Top Bar / Logo ────────────────────────────────────────── */
.logo-bar {
    background: linear-gradient(135deg, #1a0a2e 0%, #0d0d1a 100%);
    border-bottom: 2px solid #8b5cf6;
    padding: 20px 32px;
    display: flex;
    align-items: center;
    gap: 16px;
    border-radius: 12px;
    margin-bottom: 16px;
}
.logo-bar h1 {
    background: linear-gradient(90deg, #a78bfa, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 28px;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
}
.logo-bar .subtitle {
    color: #9ca3af;
    font-size: 14px;
    margin: 0;
}

/* ─── Prompt Input Area ─────────────────────────────────────── */
.prompt-area textarea {
    background: #111118 !important;
    border: 2px solid #2d2d3d !important;
    border-radius: 12px !important;
    color: #f0f0f0 !important;
    font-size: 16px !important;
    padding: 16px !important;
    min-height: 120px !important;
    transition: border-color 0.3s ease !important;
}
.prompt-area textarea:focus {
    border-color: #8b5cf6 !important;
    box-shadow: 0 0 20px rgba(139, 92, 246, 0.2) !important;
}
.prompt-area textarea::placeholder {
    color: #6b7280 !important;
}

/* ─── Generate Button ───────────────────────────────────────── */
.generate-btn {
    background: linear-gradient(135deg, #8b5cf6 0%, #06b6d4 100%) !important;
    border: none !important;
    border-radius: 12px !important;
    color: white !important;
    font-size: 18px !important;
    font-weight: 700 !important;
    padding: 14px 40px !important;
    min-height: 56px !important;
    transition: all 0.3s ease !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
}
.generate-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(139, 92, 246, 0.4) !important;
}

/* ─── Enhance Button ────────────────────────────────────────── */
.enhance-btn {
    background: transparent !important;
    border: 1px solid #8b5cf6 !important;
    border-radius: 8px !important;
    color: #a78bfa !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
}
.enhance-btn:hover {
    background: rgba(139, 92, 246, 0.15) !important;
    color: #c4b5fd !important;
}

/* ─── Settings Panel ────────────────────────────────────────── */
.settings-panel {
    background: #111118 !important;
    border: 1px solid #2d2d3d !important;
    border-radius: 12px !important;
    padding: 20px !important;
}
.settings-panel label {
    color: #c4b5fd !important;
    font-weight: 600 !important;
}

/* ─── Dropdown / Select ─────────────────────────────────────── */
.gr-dropdown, .gr-radio, .gr-checkbox {
    background: #1a1a24 !important;
    border: 1px solid #2d2d3d !important;
    color: #e0e0e0 !important;
    border-radius: 8px !important;
}

/* ─── Slider ────────────────────────────────────────────────── */
input[type="range"] {
    accent-color: #8b5cf6 !important;
}

/* ─── Video Player ──────────────────────────────────────────── */
.video-output video {
    border-radius: 12px !important;
    border: 2px solid #2d2d3d !important;
    max-height: 500px !important;
}

/* ─── Gallery ───────────────────────────────────────────────── */
.gallery-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
    gap: 12px;
}
.gallery-item {
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid #2d2d3d;
    transition: all 0.3s ease;
}
.gallery-item:hover {
    border-color: #8b5cf6;
    transform: scale(1.03);
}

/* ─── Status / Info Boxes ───────────────────────────────────── */
.status-box {
    background: #1a1a24 !important;
    border-left: 4px solid #8b5cf6 !important;
    border-radius: 0 8px 8px 0 !important;
    padding: 12px 16px !important;
    color: #e0e0e0 !important;
}
.error-box {
    background: #1a0a0a !important;
    border-left: 4px solid #ef4444 !important;
    border-radius: 0 8px 8px 0 !important;
    padding: 12px 16px !important;
    color: #fca5a5 !important;
}

/* ─── Model Description ─────────────────────────────────────── */
.model-desc {
    background: #0d0d1a;
    border: 1px solid #2d2d3d;
    border-radius: 8px;
    padding: 12px;
    color: #9ca3af;
    font-size: 13px;
    line-height: 1.6;
}

/* ─── Accordion ─────────────────────────────────────────────── */
.gr-accordion {
    border: 1px solid #2d2d3d !important;
    border-radius: 8px !important;
}

/* ─── Footer ────────────────────────────────────────────────── */
.footer-bar {
    text-align: center;
    color: #6b7280;
    font-size: 12px;
    padding: 16px;
    border-top: 1px solid #1f1f2e;
    margin-top: 24px;
}
"""


def build_logo_bar() -> gr.HTML:
    """Build the top logo/title bar component."""
    return gr.HTML(
        value="""
        <div class="logo-bar">
            <div>
                <h1>🎬 PromptToVideo AI</h1>
                <p class="subtitle">Transform your ideas into stunning videos with open-source AI</p>
            </div>
        </div>
        """
    )


def build_prompt_area() -> dict:
    """
    Build the main prompt input area with enhance button.
    Returns dict of component references.
    """
    with gr.Row():
        prompt_input = gr.Textbox(
            label="✍️ Your Prompt",
            placeholder="Describe the video you want to generate... e.g., 'A futuristic city at sunset with flying cars, neon lights reflecting on wet streets'",
            lines=4,
            elem_classes=["prompt-area"],
            show_label=True,
        )
    with gr.Row():
        enhance_btn = gr.Button(
            "✨ Enhance Prompt",
            elem_classes=["enhance-btn"],
            size="sm",
        )
        style_dropdown = gr.Dropdown(
            choices=list(STYLE_MODIFIERS_KEYS),
            value="cinematic",
            label="Style",
            scale=1,
        )
    return {
        "prompt_input": prompt_input,
        "enhance_btn": enhance_btn,
        "style_dropdown": style_dropdown,
    }


# Style modifier keys for the dropdown
STYLE_MODIFIERS_KEYS = [
    "cinematic",
    "realistic",
    "artistic",
    "scifi",
    "nature",
    "action",
    "fantasy",
]


def build_settings_panel() -> dict:
    """
    Build the settings sidebar with all generation parameters.
    Returns dict of component references.
    """
    components = {}

    with gr.Accordion("⚙️ Video Settings", open=True, elem_classes=["settings-panel"]):
        with gr.Row():
            components["model_dropdown"] = gr.Dropdown(
                choices=list(AVAILABLE_MODELS.keys()),
                value=DEFAULT_MODEL,
                label="🤖 AI Model",
                info="Select the model for video generation",
            )

        components["model_description"] = gr.HTML(
            value=f"<div class='model-desc'>{MODEL_DESCRIPTIONS[DEFAULT_MODEL]}</div>",
        )

        with gr.Row():
            components["quality_dropdown"] = gr.Dropdown(
                choices=list(QUALITY_PRESETS.keys()),
                value="Medium (512px)",
                label="📊 Video Quality",
                info="Higher quality = slower generation",
            )
            components["aspect_ratio_dropdown"] = gr.Dropdown(
                choices=list(ASPECT_RATIOS.keys()),
                value="16:9 (Landscape)",
                label="📐 Aspect Ratio",
                info="Choose landscape or portrait",
            )

        with gr.Row():
            components["duration_slider"] = gr.Slider(
                minimum=2,
                maximum=10,
                value=4,
                step=1,
                label="⏱️ Duration (seconds)",
                info="Target video duration (actual may vary by model)",
            )
            components["steps_slider"] = gr.Slider(
                minimum=10,
                maximum=50,
                value=DEFAULT_NUM_INFERENCE_STEPS,
                step=1,
                label="🔄 Inference Steps",
                info="More steps = better quality but slower",
            )

        with gr.Row():
            components["guidance_slider"] = gr.Slider(
                minimum=1.0,
                maximum=15.0,
                value=DEFAULT_GUIDANCE_SCALE,
                step=0.5,
                label="🎯 Guidance Scale (CFG)",
                info="How closely to follow the prompt",
            )
            components["seed_input"] = gr.Number(
                value=DEFAULT_SEED,
                label="🎲 Seed",
                info="-1 for random, or set for reproducibility",
                precision=0,
            )

    with gr.Accordion("🚫 Negative Prompt", open=False):
        components["negative_prompt"] = gr.Textbox(
            label="Negative Prompt",
            placeholder="What to avoid in the video...",
            value="low quality, blurry, distorted, ugly, watermark, text, jittery, flickering",
            lines=2,
        )

    return components


def build_output_area() -> dict:
    """Build the video output display area."""
    components = {}

    with gr.Row():
        components["video_output"] = gr.Video(
            label="🎥 Generated Video",
            elem_classes=["video-output"],
            show_label=True,
        )

    with gr.Row():
        components["download_btn"] = gr.DownloadButton(
            label="⬇️ Download Video",
            visible=False,
        )

    with gr.Row():
        components["status_text"] = gr.HTML(
            value="",
            elem_classes=["status-box"],
        )

    with gr.Row():
        components["metadata_json"] = gr.JSON(
            label="Generation Details",
            visible=True,
        )

    return components


def build_gallery() -> dict:
    """Build the session history gallery."""
    components = {}

    with gr.Accordion("📁 Session Gallery", open=False):
        components["gallery"] = gr.Gallery(
            label="Previously Generated Videos",
            show_label=True,
            elem_id="session-gallery",
            columns=4,
            rows=2,
            height=200,
            object_fit="cover",
        )
        components["gallery_state"] = gr.State(value=[])

    return components


def build_device_info() -> gr.HTML:
    """Build the device info display."""
    from config import get_device

    device = get_device()
    device_emoji = "🟢" if device == "cuda" else "🟡" if device == "mps" else "🔴"

    info_text = f"""
    <div style="
        background: #111118;
        border: 1px solid #2d2d3d;
        border-radius: 8px;
        padding: 8px 16px;
        color: #9ca3af;
        font-size: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    ">
        {device_emoji} Compute: <strong>{device.upper()}</strong>
        {" — CPU mode: generation will be slower" if device == "cpu" else ""}
        {" — GPU acceleration active!" if device == "cuda" else ""}
    </div>
    """
    return gr.HTML(value=info_text)
