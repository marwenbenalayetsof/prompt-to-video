"""
PromptToVideo AI - Main Application Entry Point
A local web application that generates videos from text prompts
using free and open-source AI models.

Usage:
    python app.py

The app launches at http://localhost:7860 by default.
"""

import os
import sys
import logging
import time
from pathlib import Path
from typing import Optional

# Load environment variables early
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(Path(__file__).parent / "app.log")),
    ],
)
logger = logging.getLogger("PromptToVideo")

# ─── Import application modules ──────────────────────────────────────────────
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
    DEFAULT_FPS,
    OUTPUT_DIR,
    get_device,
)
from models.generators import VideoGenerator
from utils.video_utils import post_process_video, check_ffmpeg
from utils.prompt_utils import enhance_prompt, get_style_suggestion, generate_negative_prompt
from ui.components import (
    DARK_THEME_CSS,
    build_logo_bar,
    build_settings_panel,
    build_output_area,
    build_gallery,
    build_device_info,
    STYLE_MODIFIERS_KEYS,
)

# Ensure output directory exists
OUTPUT_DIR.mkdir(exist_ok=True)

# ─── Initialize Generator ────────────────────────────────────────────────────
generator = VideoGenerator()


# ─── Event Handlers ──────────────────────────────────────────────────────────

def handle_generate(
    prompt: str,
    negative_prompt: str,
    model_name: str,
    quality: str,
    aspect_ratio: str,
    duration: int,
    inference_steps: int,
    guidance_scale: float,
    seed: int,
    gallery_state: list,
    progress=gr.Progress(),
):
    """
    Main generation handler. Called when user clicks Generate.
    Returns updated UI components with the generated video.
    """
    if not prompt or not prompt.strip():
        return (
            None,                                    # video_output
            gr.update(visible=False),                # download_btn
            "<div class='error-box'>⚠️ Please enter a prompt first!</div>",
            None,                                    # metadata
            gallery_state,                           # gallery_state (unchanged)
            [],                                      # gallery (unchanged)
        )

    prompt = prompt.strip()
    logger.info(f"Generate request: '{prompt[:80]}...' | model={model_name}")

    # Check ffmpeg availability
    if not check_ffmpeg():
        progress(0.0, desc="⚠️ ffmpeg not found - video quality may be reduced")

    try:
        # Run generation with progress tracking
        def progress_callback(fraction: float, message: str):
            progress(fraction, desc=message)

        output_path, metadata = generator.generate(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else generate_negative_prompt(
                get_style_suggestion(prompt)
            ),
            model_name=model_name,
            quality=quality,
            aspect_ratio=aspect_ratio,
            duration_seconds=int(duration),
            num_inference_steps=int(inference_steps),
            guidance_scale=float(guidance_scale),
            seed=int(seed) if seed is not None else -1,
            progress_callback=progress_callback,
        )

        # Update gallery state
        new_entry = {
            "path": output_path,
            "prompt": prompt[:60] + ("..." if len(prompt) > 60 else ""),
            "model": model_name,
        }
        gallery_state.append(new_entry)
        gallery_paths = [entry["path"] for entry in gallery_state]

        # Success message
        gen_time = metadata.get("generation_time_seconds", "?")
        status_html = f"""
        <div class='status-box'>
            ✅ <strong>Video generated successfully!</strong><br>
            ⏱️ Time: {gen_time}s | 🎞️ Frames: {metadata.get('num_frames', '?')} |
            📐 Size: {metadata.get('width', '?')}x{metadata.get('height', '?')} |
            🌱 Seed: {metadata.get('seed', '?')}
        </div>
        """

        return (
            output_path,                               # video_output
            gr.update(value=output_path, visible=True), # download_btn
            status_html,                                # status
            metadata,                                   # metadata_json
            gallery_state,                              # gallery_state
            gallery_paths,                              # gallery
        )

    except RuntimeError as e:
        error_msg = str(e)
        logger.error(f"Generation error: {error_msg}")
        status_html = f"<div class='error-box'>❌ Generation failed: {error_msg}</div>"
        return (
            None,
            gr.update(visible=False),
            status_html,
            None,
            gallery_state,
            [],
        )
    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}"
        logger.error(f"Unexpected error: {e}", exc_info=True)
        status_html = f"<div class='error-box'>❌ {error_msg}</div>"
        return (
            None,
            gr.update(visible=False),
            status_html,
            None,
            gallery_state,
            [],
        )


def handle_enhance_prompt(prompt: str, style: str) -> str:
    """Handle the Enhance Prompt button click."""
    if not prompt or not prompt.strip():
        return prompt

    # Auto-detect style if set to default
    detected_style = get_style_suggestion(prompt) if style == "auto" else style
    enhanced = enhance_prompt(prompt, style=detected_style, enhance_level="medium")
    logger.info(f"Prompt enhanced with style '{detected_style}'")
    return enhanced


def handle_model_change(model_name: str) -> str:
    """Update model description when model selection changes."""
    desc = MODEL_DESCRIPTIONS.get(model_name, "No description available.")
    return f"<div class='model-desc'>{desc}</div>"


def handle_negative_prompt_auto(prompt: str) -> str:
    """Auto-generate negative prompt based on prompt content."""
    if not prompt:
        return "low quality, blurry, distorted, ugly, watermark, text, jittery, flickering"
    style = get_style_suggestion(prompt)
    return generate_negative_prompt(style)


# ─── Build the Gradio Interface ──────────────────────────────────────────────

def build_app() -> gr.Blocks:
    """Construct the full Gradio application with all components and event wiring."""

    with gr.Blocks(
        title="PromptToVideo AI",
        analytics_enabled=False,
    ) as app:

        # ─── Logo Bar ────────────────────────────────────────────
        build_logo_bar()
        build_device_info()

        # ─── Main Layout: Two Columns ────────────────────────────
        with gr.Row(equal_height=False):

            # ─── Left Column: Settings ───────────────────────────
            with gr.Column(scale=1, min_width=320):
                settings = build_settings_panel()

            # ─── Right Column: Prompt + Output ───────────────────
            with gr.Column(scale=2):

                # Prompt area
                with gr.Row():
                    prompt_input = gr.Textbox(
                        label="✍️ Your Prompt",
                        placeholder=(
                            "Describe the video you want to generate...\n\n"
                            "e.g., A futuristic city at sunset with flying cars, "
                            "neon lights reflecting on wet streets, cinematic camera movement"
                        ),
                        lines=5,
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
                        choices=STYLE_MODIFIERS_KEYS,
                        value="cinematic",
                        label="Enhancement Style",
                        scale=1,
                    )
                    auto_neg_btn = gr.Button(
                        "🚫 Auto Negative",
                        elem_classes=["enhance-btn"],
                        size="sm",
                    )

                # Generate button
                generate_btn = gr.Button(
                    "🎬 Generate Video",
                    elem_classes=["generate-btn"],
                    variant="primary",
                    size="lg",
                )

                # Output area
                output = build_output_area()

                # Gallery
                gallery = build_gallery()

        # ─── Footer ──────────────────────────────────────────────
        gr.HTML(
            value="""
            <div class="footer-bar">
                PromptToVideo AI — Powered by open-source models from HuggingFace 🤗<br>
                Zeroscope v2 • ModelScope • AnimateDiff • Diffusers
            </div>
            """
        )

        # ─── Wire Up Events ─────────────────────────────────────

        # Model change → update description
        settings["model_dropdown"].change(
            fn=handle_model_change,
            inputs=[settings["model_dropdown"]],
            outputs=[settings["model_description"]],
        )

        # Enhance prompt button
        enhance_btn.click(
            fn=handle_enhance_prompt,
            inputs=[prompt_input, style_dropdown],
            outputs=[prompt_input],
        )

        # Auto negative prompt button
        auto_neg_btn.click(
            fn=handle_negative_prompt_auto,
            inputs=[prompt_input],
            outputs=[settings["negative_prompt"]],
        )

        # Generate button → main generation flow
        generate_btn.click(
            fn=handle_generate,
            inputs=[
                prompt_input,
                settings["negative_prompt"],
                settings["model_dropdown"],
                settings["quality_dropdown"],
                settings["aspect_ratio_dropdown"],
                settings["duration_slider"],
                settings["steps_slider"],
                settings["guidance_slider"],
                settings["seed_input"],
                gallery["gallery_state"],
            ],
            outputs=[
                output["video_output"],
                output["download_btn"],
                output["status_text"],
                output["metadata_json"],
                gallery["gallery_state"],
                gallery["gallery"],
            ],
        )

    return app


# ─── Main Entry Point ────────────────────────────────────────────────────────

def main():
    """Launch the PromptToVideo AI application."""
    logger.info("=" * 60)
    logger.info("  PromptToVideo AI - Starting Application")
    logger.info("=" * 60)

    # Print system info
    device = get_device()
    logger.info(f"  Compute Device: {device.upper()}")
    logger.info(f"  Output Directory: {OUTPUT_DIR}")
    logger.info(f"  ffmpeg Available: {check_ffmpeg()}")

    if device == "cpu":
        logger.warning(
            "  ⚠️  Running on CPU — video generation will be significantly slower. "
            "A CUDA GPU is recommended."
        )

    # Build and launch app
    app = build_app()

    # Get server configuration from environment
    server_name = os.environ.get("SERVER_NAME", "0.0.0.0")
    server_port = int(os.environ.get("SERVER_PORT", "7860"))
    share = os.environ.get("GRADIO_SHARE", "false").lower() == "true"

    logger.info(f"  Launching at http://{server_name}:{server_port}")
    logger.info(f"  Share: {share}")

    app.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        show_error=True,
        quiet=False,
        theme=gr.themes.Base(
            primary_hue="purple",
            secondary_hue="cyan",
            neutral_hue="gray",
        ),
        css=DARK_THEME_CSS,
    )


if __name__ == "__main__":
    main()
