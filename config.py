"""
PromptToVideo AI - Configuration Constants
All model names, default settings, and path constants are defined here.
"""

import os
from pathlib import Path

# ─── Project Paths ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ─── Available Models ────────────────────────────────────────────────────────
# Each entry: {display_name: hf_model_id}
AVAILABLE_MODELS = {
    "Zeroscope v2 (576w)": "cerspense/zeroscope_v2_576w",
    "Zeroscope v2 XL (576w)": "cerspense/zeroscope_v2_XL",
    "ModelScope (text-to-video-ms-1.7b)": "damo-vilab/text-to-video-ms-1.7b",
    "AnimateDiff (MotionAdapter)": "guoyww/animatediff-motion-adapter-v1-5-2",
}

# Model descriptions shown in UI when selected
MODEL_DESCRIPTIONS = {
    "Zeroscope v2 (576w)": (
        "Zeroscope v2 is a lightweight text-to-video model optimized for 576x320 resolution. "
        "Best for short, simple clips. Fast generation, good for experimentation. "
        "Trained on landscape-style content. Works well with descriptive prompts."
    ),
    "Zeroscope v2 XL (576w)": (
        "Zeroscope v2 XL is the larger sibling of Zeroscope v2 with improved quality. "
        "Still operates at 576x320 but produces sharper, more coherent video. "
        "Recommended as the primary model for best quality/speed balance."
    ),
    "ModelScope (text-to-video-ms-1.7b)": (
        "ModelScope text-to-video 1.7B is a general-purpose text-to-video model by "
        "DAMO Academy Alibaba. Generates 256x256 frames. Good for diverse content. "
        "Produces slightly lower resolution but handles a wide range of prompts well."
    ),
    "AnimateDiff (MotionAdapter)": (
        "AnimateDiff adds motion to Stable Diffusion 1.5 image generation. "
        "It uses a motion adapter to animate static images into video clips. "
        "Best used when you want artistic/creative animations from prompts."
    ),
}

# ─── Default Generation Settings ─────────────────────────────────────────────
DEFAULT_MODEL = "Zeroscope v2 (576w)"
DEFAULT_NUM_INFERENCE_STEPS = 25
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_NUM_FRAMES = 16          # number of frames to generate
DEFAULT_WIDTH = 576
DEFAULT_HEIGHT = 320
DEFAULT_FPS = 8
DEFAULT_SEED = -1                 # -1 means random seed

# ─── Quality Presets ─────────────────────────────────────────────────────────
QUALITY_PRESETS = {
    "Low (256px)": {"height": 256, "width": 256},
    "Medium (512px)": {"height": 320, "width": 576},
    "High (768px)": {"height": 480, "width": 848},
}

# ─── Aspect Ratios ───────────────────────────────────────────────────────────
ASPECT_RATIOS = {
    "16:9 (Landscape)": (16, 9),
    "9:16 (Portrait/Vertical)": (9, 16),
}

# ─── Duration / Frame Mapping ────────────────────────────────────────────────
# Map desired duration (seconds) → num_frames at default FPS
def duration_to_frames(seconds: int, fps: int = DEFAULT_FPS) -> int:
    """Convert duration in seconds to number of frames. Clamp to model limits."""
    frames = seconds * fps
    # Most models cap at 16-24 frames; use multiples of 8 for stable diffusion
    frames = max(8, min(frames, 48))
    # Round to nearest multiple of 8
    frames = (frames // 8) * 8
    if frames < 8:
        frames = 8
    return frames

# ─── Prompt Enhancement Templates ────────────────────────────────────────────
ENHANCE_PREFIXES = [
    "highly detailed, cinematic, professional quality,",
    "4k resolution, photorealistic, smooth motion,",
    "masterpiece, best quality, vivid colors,",
    "cinematic lighting, dramatic atmosphere,",
    "ultra detailed, professional cinematography,",
]

ENHANCE_SUFFIXES = [
    ", trending on artstation, 8k uhd",
    ", cinematic composition, volumetric lighting",
    ", smooth camera movement, film grain",
    ", professional color grading, bokeh",
    ", epic scale, dramatic shadows",
]

# ─── Device Configuration ────────────────────────────────────────────────────
def get_device():
    """Detect best available compute device."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"

# ─── Environment Variables ───────────────────────────────────────────────────
HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", str(BASE_DIR / ".model_cache"))

# Ensure cache directory exists
Path(HF_CACHE_DIR).mkdir(exist_ok=True)
