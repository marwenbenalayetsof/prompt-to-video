"""
PromptToVideo AI - Video Post-Processing Utilities
Handles ffmpeg-based video post-processing including resizing, cropping,
aspect ratio adjustment, sharpening, and encoding to H.264 MP4.
"""

import logging
import os
import subprocess
import shutil
from pathlib import Path
from typing import Optional

from config import OUTPUT_DIR, ASPECT_RATIOS

logger = logging.getLogger(__name__)


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available on the system PATH."""
    return shutil.which("ffmpeg") is not None


def post_process_video(
    input_path: str,
    target_width: int = 576,
    target_height: int = 320,
    aspect_ratio: str = "16:9 (Landscape)",
    sharpen: bool = True,
) -> str:
    """
    Post-process a generated video with ffmpeg:
    1. Resize/crop to target aspect ratio
    2. Apply sharpening filter
    3. Re-encode as H.264 MP4 with high quality

    Args:
        input_path: Path to the raw generated video
        target_width: Target width in pixels
        target_height: Target height in pixels
        aspect_ratio: Aspect ratio string from ASPECT_RATIOS
        sharpen: Whether to apply sharpening

    Returns:
        Path to the final processed video file
    """
    if not check_ffmpeg():
        logger.warning(
            "ffmpeg not found! Skipping post-processing. "
            "Install ffmpeg for proper video encoding."
        )
        return input_path

    if not os.path.exists(input_path):
        logger.error(f"Input video not found: {input_path}")
        return input_path

    # Generate output path
    input_stem = Path(input_path).stem.replace("raw_", "")
    output_filename = f"video_{input_stem}.mp4"
    output_path = str(OUTPUT_DIR / output_filename)

    # Calculate target dimensions based on aspect ratio
    ar_w, ar_h = ASPECT_RATIOS.get(aspect_ratio, (16, 9))

    # Ensure even dimensions (required by H.264)
    target_width = target_width if target_width % 2 == 0 else target_width + 1
    target_height = target_height if target_height % 2 == 0 else target_height + 1

    # Build ffmpeg filter chain
    filters = []

    # Scale to target size with aspect ratio, then pad/crop
    # Using scale+pad approach: scale to fit, then pad to exact dimensions
    if ar_w > ar_h:
        # Landscape
        filters.append(
            f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease"
        )
        filters.append(
            f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2:black"
        )
    else:
        # Portrait
        filters.append(
            f"scale={target_height}:{target_width}:force_original_aspect_ratio=decrease"
        )
        filters.append(
            f"pad={target_height}:{target_width}:(ow-iw)/2:(oh-ih)/2:black"
        )

    # Apply sharpening for better visual quality
    if sharpen:
        # Unsharp mask: luma_x:luma_y:luma_amount:chroma_x:chroma_y:chroma_amount
        filters.append("unsharp=5:5:0.8:3:3:0.4")

    # Build the full ffmpeg command
    filter_str = ",".join(filters)

    cmd = [
        "ffmpeg",
        "-y",                    # Overwrite output
        "-i", input_path,        # Input
        "-vf", filter_str,       # Video filters
        "-c:v", "libx264",       # H.264 codec
        "-preset", "slow",       # Slow preset for better compression
        "-crf", "18",            # High quality (lower = better, 18 is visually lossless)
        "-pix_fmt", "yuv420p",   # Compatibility pixel format
        "-movflags", "+faststart",  # Web-friendly MP4
        "-an",                   # No audio
        output_path,
    ]

    logger.info(f"Running ffmpeg: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            logger.error(f"ffmpeg error: {result.stderr}")
            # Try simpler command without complex filters
            return _simple_encode(input_path, output_path)
    except subprocess.TimeoutExpired:
        logger.warning("ffmpeg timed out, using simple encode")
        return _simple_encode(input_path, output_path)
    except Exception as e:
        logger.error(f"ffmpeg failed: {e}")
        return _simple_encode(input_path, output_path)

    # Clean up raw file if different from output
    if input_path != output_path and os.path.exists(input_path):
        try:
            os.remove(input_path)
        except Exception:
            pass

    logger.info(f"Post-processing complete: {output_path}")
    return output_path


def _simple_encode(input_path: str, output_path: str) -> str:
    """
    Simple ffmpeg encode without complex filters.
    Fallback when advanced post-processing fails.
    """
    # Ensure output_path is different from input
    if input_path == output_path:
        base = Path(input_path).stem
        output_path = str(OUTPUT_DIR / f"video_{base}_final.mp4")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        output_path,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0:
            # Clean up raw file
            if input_path != output_path and os.path.exists(input_path):
                try:
                    os.remove(input_path)
                except Exception:
                    pass
            return output_path
        else:
            logger.error(f"Simple encode failed: {result.stderr}")
            return input_path
    except Exception as e:
        logger.error(f"Simple encode exception: {e}")
        return input_path


def get_video_info(video_path: str) -> dict:
    """
    Get video metadata using ffprobe.
    Returns dict with width, height, duration, fps, codec.
    """
    if not check_ffmpeg():
        return {}

    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        video_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            import json
            info = json.loads(result.stdout)
            streams = info.get("streams", [])
            video_stream = next(
                (s for s in streams if s.get("codec_type") == "video"), {}
            )
            return {
                "width": video_stream.get("width"),
                "height": video_stream.get("height"),
                "duration": info.get("format", {}).get("duration"),
                "fps": eval(video_stream.get("r_frame_rate", "0/1"))
                if "/" in str(video_stream.get("r_frame_rate", "0"))
                else video_stream.get("r_frame_rate"),
                "codec": video_stream.get("codec_name"),
            }
    except Exception as e:
        logger.error(f"ffprobe failed: {e}")

    return {}
