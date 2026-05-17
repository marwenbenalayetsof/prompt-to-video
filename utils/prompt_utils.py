"""
PromptToVideo AI - Prompt Enhancement Utilities
Provides rule-based and optional LLM-based prompt enhancement
for better video generation results.
"""

import random
import logging
from typing import Optional

from config import ENHANCE_PREFIXES, ENHANCE_SUFFIXES

logger = logging.getLogger(__name__)

# ─── Quality keywords to append to enhanced prompts ──────────────────────────
QUALITY_KEYWORDS = [
    "high quality",
    "detailed",
    "professional",
    "cinematic",
    "smooth motion",
    "sharp focus",
    "vivid colors",
    "high resolution",
]

# ─── Style modifiers for different video types ───────────────────────────────
STYLE_MODIFIERS = {
    "cinematic": "cinematic composition, film grain, dramatic lighting, anamorphic lens",
    "realistic": "photorealistic, natural lighting, 8k uhd, dslr quality",
    "artistic": "artistic style, painterly, expressive, creative composition",
    "scifi": "futuristic, sci-fi atmosphere, neon lights, cyberpunk aesthetic",
    "nature": "natural scenery, golden hour lighting, serene atmosphere, organic textures",
    "action": "dynamic motion, fast-paced, action sequence, dramatic angle",
    "fantasy": "fantasy world, magical atmosphere, ethereal lighting, mystical",
}

# ─── Negative prompt suggestions ─────────────────────────────────────────────
DEFAULT_NEGATIVE_PROMPT = (
    "low quality, blurry, distorted, ugly, bad anatomy, "
    "deformed, watermark, text, logo, oversaturated, "
    "jittery, flickering, low resolution, noise, artifacts"
)


def enhance_prompt(
    prompt: str,
    style: str = "cinematic",
    enhance_level: str = "medium",
) -> str:
    """
    Enhance a text prompt for better video generation results.

    Uses rule-based enhancement with quality keywords and style modifiers.
    Enhancement adds descriptive terms that help diffusion models produce
    better, more detailed, and more professional-looking videos.

    Args:
        prompt: The original user prompt
        style: Style modifier to apply (cinematic, realistic, artistic, etc.)
        enhance_level: Level of enhancement ('light', 'medium', 'heavy')

    Returns:
        Enhanced prompt string
    """
    if not prompt or not prompt.strip():
        return prompt

    prompt = prompt.strip()

    # Check if prompt is already detailed (heuristic: long prompts are usually detailed)
    word_count = len(prompt.split())

    # Build enhanced prompt
    enhanced_parts = []

    # Add quality prefix based on enhancement level
    if enhance_level == "light":
        prefix = random.choice(ENHANCE_PREFIXES[:2])  # Simple prefixes
        enhanced_parts.append(prefix)
    elif enhance_level == "medium":
        prefix = random.choice(ENHANCE_PREFIXES[:3])
        enhanced_parts.append(prefix)
    else:  # heavy
        prefix = random.choice(ENHANCE_PREFIXES)
        enhanced_parts.append(prefix)

    # Add the original prompt
    enhanced_parts.append(prompt)

    # Add style modifier if applicable
    style_text = STYLE_MODIFIERS.get(style, STYLE_MODIFIERS["cinematic"])
    if style_text:
        enhanced_parts.append(style_text)

    # Add quality suffix based on enhancement level
    if enhance_level == "light":
        suffix = random.choice(ENHANCE_SUFFIXES[:2])
    elif enhance_level == "medium":
        suffix = random.choice(ENHANCE_SUFFIXES[:3])
    else:
        suffix = random.choice(ENHANCE_SUFFIXES)
    enhanced_parts.append(suffix)

    # Combine all parts
    enhanced = ", ".join(enhanced_parts)

    # Clean up any double commas or spaces
    enhanced = enhanced.replace(",,", ",").replace(", ,", ",")
    enhanced = enhanced.strip(", ").strip()

    logger.info(f"Prompt enhanced: '{prompt[:50]}...' -> '{enhanced[:80]}...'")
    return enhanced


def get_style_suggestion(prompt: str) -> str:
    """
    Analyze a prompt and suggest the best style modifier.

    Uses keyword matching to detect common themes and suggest
    the most appropriate style for video generation.

    Args:
        prompt: The user's prompt text

    Returns:
        Suggested style key from STYLE_MODIFIERS
    """
    prompt_lower = prompt.lower()

    # Keyword-to-style mapping
    style_keywords = {
        "scifi": ["space", "futuristic", "robot", "cyber", "neon", "sci-fi", "alien", "technology", "hologram"],
        "nature": ["forest", "ocean", "mountain", "sunset", "river", "garden", "landscape", "wildlife", "nature"],
        "action": ["fight", "race", "explosion", "chase", "speed", "fast", "action", "battle", "running"],
        "fantasy": ["magic", "dragon", "wizard", "fairy", "castle", "enchanted", "mythical", "spell"],
        "artistic": ["painting", "art", "abstract", "surreal", "creative", "colorful", "stylized"],
        "realistic": ["realistic", "photo", "real", "documentary", "life", "everyday", "street"],
        "cinematic": ["cinematic", "movie", "film", "dramatic", "epic", "scene", "camera"],
    }

    # Score each style based on keyword matches
    scores = {}
    for style, keywords in style_keywords.items():
        score = sum(1 for kw in keywords if kw in prompt_lower)
        scores[style] = score

    # Return highest scoring style, default to cinematic
    best_style = max(scores, key=scores.get)
    if scores[best_style] == 0:
        return "cinematic"
    return best_style


def generate_negative_prompt(style: str = "default") -> str:
    """
    Generate an appropriate negative prompt based on the style.

    Args:
        style: Style of generation

    Returns:
        Negative prompt string
    """
    base = DEFAULT_NEGATIVE_PROMPT

    style_negatives = {
        "cinematic": ", shaky camera, poor lighting, amateur, low budget",
        "realistic": ", cartoon, anime, drawing, painting, illustration, CGI",
        "artistic": ", photorealistic, boring, plain, simple, generic",
        "scifi": ", medieval, old, ancient, rustic, vintage, historical",
        "nature": ", urban, city, industrial, pollution, artificial, synthetic",
        "action": ", slow, static, boring, still, calm, peaceful",
        "fantasy": ", modern, realistic, mundane, ordinary, everyday",
    }

    extra = style_negatives.get(style, "")
    return base + extra
