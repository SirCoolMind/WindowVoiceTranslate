"""Configure HuggingFace caches and NVIDIA CUDA/cuDNN DLL paths inside D:\\Projects\\WindowVoiceTranslate\\models."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from window_voice_translate import MODELS_DIR

_DLL_HANDLES: list[object] = []
_CONFIGURED = False


def configure_environment() -> None:
    """Point HF caches to local models/ and register pip-installed NVIDIA DLL dirs."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    hf_cache = MODELS_DIR / "cache" / "huggingface"
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_cache))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_cache))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_cache))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    nvidia_root = site_packages / "nvidia"
    extra_bins: list[str] = []
    if nvidia_root.is_dir():
        for bin_dir in sorted(nvidia_root.glob("*/bin")):
            if bin_dir.is_dir():
                extra_bins.append(str(bin_dir))

    # Also check ctranslate2 bundled DLL dir if any
    ct2_dir = site_packages / "ctranslate2"
    if ct2_dir.is_dir():
        extra_bins.append(str(ct2_dir))

    if extra_bins:
        current_path = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(extra_bins) + os.pathsep + current_path
        if hasattr(os, "add_dll_directory"):
            for p in extra_bins:
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(p))
                except OSError:
                    pass


def is_cuda_available() -> tuple[bool, str]:
    """Return (available, human_status) using ctranslate2 after DLL registration."""
    configure_environment()
    try:
        import ctranslate2

        count = ctranslate2.get_cuda_device_count()
        if count > 0:
            return True, f"CUDA Ready ({count} GPU)"
        return False, "No CUDA GPU detected (CPU fallback)"
    except Exception as exc:
        return False, f"CUDA unavailable: {exc}"
