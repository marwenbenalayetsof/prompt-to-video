"""
PromptToVideo AI - Video Generators
Handles the actual video generation process for each supported model.
Provides step-by-step progress tracking and automatic frame handling.
"""

import logging
import time
from typing import Optional, Callable, List, Tuple

import torch
import numpy as np
from PIL import Image

from config import (
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_NUM_FRAMES,
    DEFAULT_FPS,
    DEFAULT_SEED,
    duration_to_frames,
    QUALITY_PRESETS,
    ASPECT_RATIOS,
    OUTPUT_DIR,
    get_device,
)
from models.loader import ModelManager

logger = logging.getLogger(__name__)


class VideoGenerator:
    """
    Main video generation controller. Uses ModelManager to load models
    and generates video frames from text prompts.
    """

    def __init__(self):
        self.model_manager = ModelManager()
        self.device = get_device()

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        model_name: str = "Zeroscope v2 (576w)",
        quality: str = "Medium (512px)",
        aspect_ratio: str = "16:9 (Landscape)",
        duration_seconds: int = 4,
        num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        seed: int = DEFAULT_SEED,
        progress_callback: Optional[Callable] = None,
    ) -> Tuple[str, dict]:
        """
        Generate a video from a text prompt.

        Args:
            prompt: Text description of the video to generate
            negative_prompt: What to avoid in generation
            model_name: Display name of the model to use
            quality: Quality preset string
            aspect_ratio: Aspect ratio string
            duration_seconds: Target duration in seconds
            num_inference_steps: Number of denoising steps
            guidance_scale: CFG scale for prompt adherence
            seed: Reproducibility seed (-1 for random)
            progress_callback: Optional callback(progress: float, message: str)

        Returns:
            Tuple of (output_video_path, generation_metadata_dict)
        """
        start_time = time.time()

        # Calculate generation parameters
        num_frames = duration_to_frames(duration_seconds)
        quality_settings = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["Medium (512px)"])
        height = quality_settings["height"]
        width = quality_settings["width"]

        # Adjust for aspect ratio
        ar_w, ar_h = ASPECT_RATIOS.get(aspect_ratio, (16, 9))
        if ar_w < ar_h:
            # Portrait: swap width/height
            width, height = min(width, height), max(width, height)
        else:
            # Landscape: ensure width > height
            width, height = max(width, height), min(width, height)

        # Ensure dimensions are multiples of 8 (required by VAE)
        width = (width // 8) * 8
        height = (height // 8) * 8

        # Handle seed
        if seed == -1 or seed is None:
            seed = torch.randint(0, 2**32, (1,)).item()
        generator = torch.manual_seed(seed)
        if self.device == "cuda":
            generator = torch.cuda.manual_seed(seed)

        logger.info(
            f"Generating video: prompt='{prompt[:80]}...' | model={model_name} | "
            f"size={width}x{height} | frames={num_frames} | steps={num_inference_steps} | "
            f"guidance={guidance_scale} | seed={seed}"
        )

        if progress_callback:
            progress_callback(0.0, "Loading model...")

        # Load model
        pipeline = self.model_manager.load_model(model_name, progress_callback)

        if progress_callback:
            progress_callback(0.1, "Starting generation...")

        # Build generation kwargs
        gen_kwargs = {
            "prompt": prompt,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "num_frames": num_frames,
            "height": height,
            "width": width,
            "generator": generator,
        }

        # Add negative prompt if provided
        if negative_prompt:
            gen_kwargs["negative_prompt"] = negative_prompt

        # Model-specific adjustments
        if "ModelScope" in model_name:
            # ModelScope works best at 256x256
            gen_kwargs["height"] = min(gen_kwargs["height"], 256)
            gen_kwargs["width"] = min(gen_kwargs["width"], 256)
            gen_kwargs["num_frames"] = min(gen_kwargs["num_frames"], 16)
        elif "AnimateDiff" in model_name:
            # AnimateDiff doesn't take num_frames in standard way
            gen_kwargs["num_frames"] = min(gen_kwargs["num_frames"], 16)
        elif "Zeroscope" in model_name:
            # Zeroscope optimal resolution
            if "576w" in model_name and "XL" not in model_name:
                gen_kwargs["height"] = 320
                gen_kwargs["width"] = 576

        # Create a wrapper callback for diffusers pipeline
        step_callback = self._make_step_callback(
            num_inference_steps, progress_callback
        )

        if step_callback is not None:
            gen_kwargs["callback"] = step_callback
            gen_kwargs["callback_steps"] = 1

        # Generate
        try:
            with torch.no_grad():
                # Use automatic mixed precision on CUDA for speed
                if self.device == "cuda":
                    with torch.autocast("cuda", dtype=torch.float16):
                        result = pipeline(**gen_kwargs)
                else:
                    result = pipeline(**gen_kwargs)
        except torch.cuda.OutOfMemoryError:
            # Retry with smaller dimensions
            logger.warning("OOM detected, retrying with smaller resolution...")
            gen_kwargs["height"] = gen_kwargs["height"] // 2
            gen_kwargs["width"] = gen_kwargs["width"] // 2
            gen_kwargs["num_frames"] = max(8, gen_kwargs["num_frames"] // 2)
            torch.cuda.empty_cache()
            gc.collect()

            with torch.no_grad():
                result = pipeline(**gen_kwargs)
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise RuntimeError(f"Video generation failed: {str(e)}") from e

        # Extract video frames
        if progress_callback:
            progress_callback(0.85, "Extracting frames...")

        frames = self._extract_frames(result)

        if frames is None or len(frames) == 0:
            raise RuntimeError("Model produced no frames. Try a different model or prompt.")

        if progress_callback:
            progress_callback(0.9, "Saving video...")

        # Save video
        output_path = self._save_video(frames, fps=DEFAULT_FPS)

        # Post-process with ffmpeg
        if progress_callback:
            progress_callback(0.92, "Post-processing video...")

        from utils.video_utils import post_process_video
        final_path = post_process_video(
            output_path,
            target_width=width,
            target_height=height,
            aspect_ratio=aspect_ratio,
        )

        generation_time = time.time() - start_time

        # Build metadata
        metadata = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "model": model_name,
            "quality": quality,
            "aspect_ratio": aspect_ratio,
            "duration_target": duration_seconds,
            "num_frames": len(frames),
            "actual_fps": DEFAULT_FPS,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "generation_time_seconds": round(generation_time, 2),
            "output_path": str(final_path),
            "device": self.device,
        }

        if progress_callback:
            progress_callback(1.0, "Done!")

        logger.info(
            f"Generation complete: {len(frames)} frames, "
            f"{generation_time:.1f}s, saved to {final_path}"
        )

        return str(final_path), metadata

    def _make_step_callback(
        self, total_steps: int, progress_callback: Optional[Callable]
    ) -> Optional[Callable]:
        """Create a callback for diffusers pipeline to report progress."""
        if progress_callback is None:
            return None

        step_counter = [0]  # Use list for mutability in closure

        def callback(pipe, step: int, timestep, callback_kwargs):
            step_counter[0] += 1
            # Progress from 0.1 (after model load) to 0.85 (before saving)
            progress = 0.1 + (0.75 * step_counter[0] / total_steps)
            progress = min(progress, 0.85)
            message = f"Generating... Step {step_counter[0]}/{total_steps}"
            progress_callback(progress, message)
            return callback_kwargs

        return callback

    def _extract_frames(self, result) -> Optional[List[np.ndarray]]:
        """Extract frames from pipeline output in various formats."""
        # Diffusers can return frames in different formats
        if hasattr(result, "frames") and result.frames is not None:
            frames_data = result.frames
            # frames might be a list of lists of PIL images, or a tensor
            if isinstance(frames_data, (list, tuple)):
                # Could be [[PIL, PIL, ...]] or [tensor]
                if len(frames_data) > 0 and isinstance(frames_data[0], (list, tuple)):
                    # Nested list: [[PIL_img1, PIL_img2, ...]]
                    pil_frames = frames_data[0]
                    return [np.array(f.convert("RGB")) for f in pil_frames]
                elif len(frames_data) > 0 and isinstance(frames_data[0], Image.Image):
                    return [np.array(f.convert("RGB")) for f in frames_data]
                elif len(frames_data) > 0 and isinstance(frames_data[0], np.ndarray):
                    return [f for f in frames_data]
            elif isinstance(frames_data, torch.Tensor):
                # Shape: (1, num_frames, C, H, W) or (num_frames, C, H, W)
                tensor = frames_data
                if tensor.dim() == 5:
                    tensor = tensor[0]  # Remove batch dim
                return [
                    (tensor[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    for i in range(tensor.shape[0])
                ]

        # Try accessing 'images' attribute
        if hasattr(result, "images") and result.images is not None:
            images = result.images
            if isinstance(images, (list, tuple)):
                return [np.array(img.convert("RGB")) for img in images]

        # Try direct iteration
        if isinstance(result, (list, tuple)):
            if len(result) > 0 and isinstance(result[0], Image.Image):
                return [np.array(f.convert("RGB")) for f in result]
            elif len(result) > 0 and isinstance(result[0], np.ndarray):
                return list(result)

        logger.warning("Could not extract frames from pipeline output")
        return None

    def _save_video(self, frames: List[np.ndarray], fps: int = 8) -> str:
        """Save frames as a raw video file using imageio-ffmpeg."""
        import imageio

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"raw_{timestamp}.mp4"
        output_path = OUTPUT_DIR / filename

        try:
            writer = imageio.get_writer(
                str(output_path),
                fps=fps,
                codec="libx264",
                quality=8,
                pixelformat="yuv420p",
            )
            for frame in frames:
                writer.append_data(frame)
            writer.close()
        except Exception as e:
            logger.warning(f"imageio write failed ({e}), trying OpenCV...")
            try:
                import cv2

                h, w = frames[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
                for frame in frames:
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    out.write(frame_bgr)
                out.release()
            except Exception as e2:
                logger.error(f"OpenCV write also failed: {e2}")
                raise RuntimeError(f"Failed to save video: {e2}") from e2

        return str(output_path)


# Need gc import at module level for OOM retry
import gc
