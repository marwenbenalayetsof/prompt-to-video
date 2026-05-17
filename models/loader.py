"""
PromptToVideo AI - Model Loader
Handles loading, caching, and management of HuggingFace diffusion models.
Supports Zeroscope, ModelScope, and AnimateDiff models with automatic
device detection and memory optimization.
"""

import logging
import gc
from typing import Optional, Dict, Any

import torch
from diffusers import (
    DiffusionPipeline,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
)

# Optional imports that may not exist in all diffusers versions
try:
    from diffusers import TextToVideoSDPipeline
except ImportError:
    TextToVideoSDPipeline = None

try:
    from diffusers import StableDiffusionPipeline
except ImportError:
    StableDiffusionPipeline = None

try:
    from diffusers import AnimateDiffPipeline
except ImportError:
    AnimateDiffPipeline = None

try:
    from diffusers import MotionAdapter
except ImportError:
    MotionAdapter = None
from config import (
    AVAILABLE_MODELS,
    HF_CACHE_DIR,
    HF_TOKEN,
    get_device,
)

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Singleton-style manager for loading and caching video generation models.
    Only one model is loaded at a time to conserve GPU/CPU memory.
    When a different model is requested, the previous one is unloaded.
    """

    _instance: Optional["ModelManager"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.current_model_name: Optional[str] = None
        self.current_pipeline: Optional[Any] = None
        self.device = get_device()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        logger.info(f"ModelManager initialized | device={self.device} | dtype={self.dtype}")

    def load_model(self, model_display_name: str, progress_callback=None) -> Any:
        """
        Load a model by its display name from AVAILABLE_MODELS.
        If the requested model is already loaded, return it immediately.
        Otherwise, unload the current model and load the new one.

        Args:
            model_display_name: Key from AVAILABLE_MODELS dict
            progress_callback: Optional callable(progress: float, message: str)

        Returns:
            The loaded pipeline object
        """
        if model_display_name not in AVAILABLE_MODELS:
            raise ValueError(
                f"Unknown model: {model_display_name}. "
                f"Available: {list(AVAILABLE_MODELS.keys())}"
            )

        # Return cached if same model
        if self.current_model_name == model_display_name and self.current_pipeline is not None:
            logger.info(f"Model '{model_display_name}' already loaded, reusing.")
            return self.current_pipeline

        # Unload previous model
        self.unload_current_model()

        model_id = AVAILABLE_MODELS[model_display_name]
        logger.info(f"Loading model: {model_display_name} ({model_id})")

        try:
            if progress_callback:
                progress_callback(0.1, f"Downloading/loading {model_display_name}...")

            pipeline = self._load_pipeline(model_display_name, model_id, progress_callback)

            if progress_callback:
                progress_callback(0.9, "Moving model to device...")

            # Move to device
            if self.device == "cuda":
                pipeline = pipeline.to("cuda", dtype=self.dtype)
            elif self.device == "mps":
                pipeline = pipeline.to("mps")
            else:
                # CPU mode - keep float32 but enable memory optimizations
                pipeline = pipeline.to("cpu")

            # Enable memory-efficient attention on CUDA
            if self.device == "cuda":
                try:
                    pipeline.enable_model_cpu_offload()
                    logger.info("Enabled CPU offload for memory efficiency")
                except Exception:
                    try:
                        pipeline.enable_attention_slicing()
                        logger.info("Enabled attention slicing")
                    except Exception:
                        pass

            self.current_pipeline = pipeline
            self.current_model_name = model_display_name

            if progress_callback:
                progress_callback(1.0, "Model loaded successfully!")

            logger.info(f"Model '{model_display_name}' loaded successfully on {self.device}")
            return self.current_pipeline

        except Exception as e:
            logger.error(f"Failed to load model {model_display_name}: {e}")
            self.current_pipeline = None
            self.current_model_name = None
            raise RuntimeError(
                f"Failed to load model '{model_display_name}'. Error: {str(e)}\n"
                f"Please check your internet connection and ensure the model is available on HuggingFace."
            ) from e

    def _load_pipeline(
        self, model_display_name: str, model_id: str, progress_callback
    ) -> Any:
        """Load the appropriate pipeline based on model type."""

        kwargs = {
            "cache_dir": HF_CACHE_DIR,
            "torch_dtype": self.dtype,
        }
        if HF_TOKEN:
            kwargs["token"] = HF_TOKEN

        if "Zeroscope" in model_display_name:
            return self._load_zeroscope(model_id, kwargs, progress_callback)
        elif "ModelScope" in model_display_name:
            return self._load_modelscope(model_id, kwargs, progress_callback)
        elif "AnimateDiff" in model_display_name:
            return self._load_animatediff(model_id, kwargs, progress_callback)
        else:
            # Generic fallback
            if progress_callback:
                progress_callback(0.3, f"Loading generic pipeline for {model_id}...")
            return DiffusionPipeline.from_pretrained(model_id, **kwargs)

    def _load_zeroscope(self, model_id: str, kwargs: dict, progress_callback) -> Any:
        """Load Zeroscope v2 text-to-video pipeline."""
        if progress_callback:
            progress_callback(0.2, f"Loading Zeroscope pipeline: {model_id}...")

        try:
            if TextToVideoSDPipeline is not None:
                pipe = TextToVideoSDPipeline.from_pretrained(model_id, **kwargs)
            else:
                pipe = DiffusionPipeline.from_pretrained(model_id, **kwargs)
        except Exception:
            # Fallback to generic DiffusionPipeline
            if progress_callback:
                progress_callback(0.3, "Falling back to generic pipeline loader...")
            pipe = DiffusionPipeline.from_pretrained(model_id, **kwargs)

        # Use DPM solver for faster inference
        if progress_callback:
            progress_callback(0.6, "Configuring scheduler...")

        try:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        except Exception:
            logger.warning("Could not set DPMSolver scheduler, using default")

        return pipe

    def _load_modelscope(self, model_id: str, kwargs: dict, progress_callback) -> Any:
        """Load ModelScope text-to-video pipeline."""
        if progress_callback:
            progress_callback(0.2, f"Loading ModelScope pipeline: {model_id}...")

        try:
            if TextToVideoSDPipeline is not None:
                pipe = TextToVideoSDPipeline.from_pretrained(model_id, **kwargs)
            else:
                pipe = DiffusionPipeline.from_pretrained(model_id, **kwargs)
        except Exception:
            if progress_callback:
                progress_callback(0.3, "Falling back to generic pipeline loader...")
            pipe = DiffusionPipeline.from_pretrained(model_id, **kwargs)

        if progress_callback:
            progress_callback(0.6, "Configuring scheduler...")

        try:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        except Exception:
            logger.warning("Could not set DPMSolver scheduler, using default")

        return pipe

    def _load_animatediff(self, model_id: str, kwargs: dict, progress_callback) -> Any:
        """Load AnimateDiff pipeline with motion adapter."""
        if progress_callback:
            progress_callback(0.2, f"Loading AnimateDiff motion adapter: {model_id}...")

        # Check if AnimateDiff components are available
        if MotionAdapter is None or AnimateDiffPipeline is None:
            logger.warning("AnimateDiffPipeline or MotionAdapter not available in this diffusers version. Using generic pipeline.")
            if progress_callback:
                progress_callback(0.3, "AnimateDiff not available, using generic loader...")
            return DiffusionPipeline.from_pretrained(model_id, **kwargs)

        try:
            adapter = MotionAdapter.from_pretrained(model_id, cache_dir=HF_CACHE_DIR)
        except Exception as e:
            logger.warning(f"Failed to load motion adapter: {e}. Falling back to generic.")
            return DiffusionPipeline.from_pretrained(model_id, **kwargs)

        if progress_callback:
            progress_callback(0.5, "Loading base Stable Diffusion model...")

        # AnimateDiff requires a base SD 1.5 model
        sd_base = "runwayml/stable-diffusion-v1-5"
        try:
            pipe = AnimateDiffPipeline.from_pretrained(
                sd_base,
                motion_adapter=adapter,
                cache_dir=HF_CACHE_DIR,
                torch_dtype=self.dtype,
            )
        except Exception:
            # Fallback: try without explicit AnimateDiffPipeline class
            logger.warning("AnimateDiffPipeline not available, using generic approach")
            pipe = DiffusionPipeline.from_pretrained(
                sd_base,
                cache_dir=HF_CACHE_DIR,
                torch_dtype=self.dtype,
            )

        if progress_callback:
            progress_callback(0.7, "Configuring scheduler...")

        try:
            pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
        except Exception:
            logger.warning("Could not set Euler scheduler for AnimateDiff")

        return pipe

    def unload_current_model(self):
        """Unload the currently loaded model to free memory."""
        if self.current_pipeline is not None:
            logger.info(f"Unloading model: {self.current_model_name}")
            del self.current_pipeline
            self.current_pipeline = None
            self.current_model_name = None

            # Force garbage collection and clear CUDA cache
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            logger.info("Model unloaded, memory freed")

    def get_loaded_model_name(self) -> Optional[str]:
        """Return the display name of the currently loaded model."""
        return self.current_model_name

    def get_device_info(self) -> str:
        """Return human-readable device information."""
        info = f"Device: {self.device.upper()}"
        if self.device == "cuda":
            try:
                gpu_name = torch.cuda.get_device_name(0)
                vram = torch.cuda.get_device_properties(0).total_mem / (1024**3)
                info += f" ({gpu_name}, {vram:.1f} GB VRAM)"
            except Exception:
                pass
        elif self.device == "cpu":
            info += " (Generation will be slower on CPU)"
        return info

    def is_model_loaded(self) -> bool:
        """Check if a model is currently loaded."""
        return self.current_pipeline is not None
