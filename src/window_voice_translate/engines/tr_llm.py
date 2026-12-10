"""Local LLM Translation engine: managed llama-server.exe, LM Studio, Ollama, or OpenAI-compatible API."""

from __future__ import annotations

import atexit
import logging
import re
import subprocess
import threading
import time
from pathlib import Path

import requests

from window_voice_translate.core.cuda_env import is_cuda_available
from window_voice_translate.core.settings import SettingsRepository
from window_voice_translate.core.types import (
    AppSettings,
    ComputeMode,
    LlmBackend,
    SupportedLanguage,
    TranslationEngineType,
    TranslationResult,
)
from window_voice_translate.engines.base import TranslationEngine
from window_voice_translate.models.manager import ModelManager

logger = logging.getLogger(__name__)

_LLAMA_HOST = "127.0.0.1"
_LLAMA_PORT = 18089
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def normalize_openai_base_url(url: str) -> str:
    """Normalize a local or remote OpenAI-compatible base URL to end at its versioned root (e.g. .../v1)."""
    clean = (url or "").strip().rstrip("/")
    if not clean:
        return "http://localhost:1234/v1"
    for suffix in ("/chat/completions", "/completions", "/models"):
        if clean.lower().endswith(suffix):
            clean = clean[: -len(suffix)].rstrip("/")
    # Check path portion after scheme://host
    if "://" in clean:
        after_scheme = clean.split("://", 1)[1]
        path_part = after_scheme.split("/", 1)[1] if "/" in after_scheme else ""
    else:
        path_part = clean.split("/", 1)[1] if "/" in clean else ""
    if not path_part or not any(
        seg.lower().startswith("v1") or seg.lower().startswith("v2")
        for seg in path_part.split("/")
    ):
        clean = f"{clean}/v1"
    return clean


def fetch_api_models(base_url: str, api_key: str = "", timeout: float = 4.0) -> list[str]:
    """Query an OpenAI-compatible /v1/models endpoint (with Ollama /api/tags fallback)."""
    v1_base = normalize_openai_base_url(base_url)
    headers: dict[str, str] = {}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    resp = requests.get(f"{v1_base}/models", headers=headers, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()

    models: list[str] = []
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("id"):
                    models.append(str(item["id"]))
        if not models and isinstance(payload.get("models"), list):
            for item in payload["models"]:
                if isinstance(item, dict) and (item.get("id") or item.get("name")):
                    models.append(str(item.get("id") or item.get("name")))
    return models


def clean_llm_output(raw: str) -> str:
    """Strip reasoning <think> blocks, surrounding quotes, and collapse to one clean subtitle line."""
    text = _THINK_BLOCK_RE.sub("", raw or "")
    text = text.strip().strip('"').strip()
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def _build_system_prompt(
    source: SupportedLanguage,
    target: SupportedLanguage,
    uncensored_slang: bool,
) -> str:
    src_name = "spoken speech" if source == SupportedLanguage.AUTO else f"spoken {source.display_name}"
    tgt_name = target.display_name
    if uncensored_slang:
        return (
            f"You are a live stream subtitle translator converting {src_name} into natural {tgt_name}. "
            "Preserve casual speech (banmal), internet/idol slang, hype reactions, and profanity/swearing "
            "(such as 씨발, 개빡치네, 미쳤다) faithfully and colloquially without censoring or softening them. "
            "Output ONLY the translated subtitle text on one clean line with no quotes, notes, or explanations."
        )
    return (
        f"You are a live stream subtitle translator converting {src_name} into natural {tgt_name}. "
        "Keep casual spoken phrasing natural while keeping strong profanity mild. "
        "Output ONLY the translated subtitle text with no quotes, notes, or explanations."
    )


class LocalLlmTranslationEngine(TranslationEngine):
    engine_type = TranslationEngineType.LOCAL_LLM

    def __init__(
        self,
        model_manager: ModelManager,
        settings_repo: SettingsRepository,
    ) -> None:
        self._model_manager = model_manager
        self._settings_repo = settings_repo
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._loaded_key: tuple[str, int] | None = None
        self._cached_api_model: tuple[str, str] | None = None
        atexit.register(self.release)

    def _desired_ngl(self, compute_mode: ComputeMode) -> int:
        if compute_mode == ComputeMode.CPU_ONLY:
            return 0
        cuda_ok, _ = is_cuda_available()
        return 99 if cuda_ok else 0

    def _ensure_llama_server(self, settings: AppSettings, compute_mode: ComputeMode) -> str:
        exe = self._model_manager.resolve_llama_server_exe()
        if not exe:
            raise RuntimeError(
                "llama.cpp server is not downloaded. Open Models tab to download llama-server.exe, "
                "or switch LLM Backend to LM Studio / Ollama."
            )
        gguf = self._model_manager.resolve_llm_gguf(
            settings.llm_model_id,
            settings.llm_custom_gguf_path,
        )
        if not gguf:
            raise RuntimeError(
                "No GGUF LLM model downloaded or imported. Open Models tab to download Qwen2.5-3B, "
                "or switch LLM Backend to LM Studio / Ollama."
            )

        ngl = self._desired_ngl(compute_mode)
        key = (str(gguf), ngl)
        if self._proc is not None and self._proc.poll() is None and self._loaded_key == key:
            return f"http://{_LLAMA_HOST}:{_LLAMA_PORT}/v1/chat/completions"

        self._stop_server_locked()

        cmd = [
            str(exe),
            "-m",
            str(gguf),
            "--host",
            _LLAMA_HOST,
            "--port",
            str(_LLAMA_PORT),
            "-c",
            "2048",
            "-ngl",
            str(ngl),
        ]
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(exe.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creation_flags,
        )
        self._loaded_key = key

        health_url = f"http://{_LLAMA_HOST}:{_LLAMA_PORT}/health"
        deadline = time.monotonic() + 35.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = ""
                if self._proc.stderr is not None:
                    err = self._proc.stderr.read().decode("utf-8", errors="replace")[-400:]
                self._stop_server_locked()
                raise RuntimeError(f"llama-server exited prematurely: {err}")
            try:
                r = requests.get(health_url, timeout=1.0)
                if r.status_code == 200:
                    return f"http://{_LLAMA_HOST}:{_LLAMA_PORT}/v1/chat/completions"
            except requests.RequestException:
                pass
            time.sleep(0.35)

        self._stop_server_locked()
        raise TimeoutError("Timed out waiting for llama-server to load GGUF model.")

    def _resolve_api_model(self, v1_base: str, settings: AppSettings) -> str:
        explicit = settings.llm_api_model.strip()
        if explicit:
            return explicit
        if self._cached_api_model and self._cached_api_model[0] == v1_base:
            return self._cached_api_model[1]
        try:
            models = fetch_api_models(v1_base, settings.llm_api_key, timeout=2.5)
            if models:
                self._cached_api_model = (v1_base, models[0])
                return models[0]
        except Exception:
            pass
        if settings.llm_backend == LlmBackend.OLLAMA:
            return "qwen2.5:3b"
        return "local-model"

    def initialize(
        self,
        source: SupportedLanguage,
        target: SupportedLanguage,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> None:
        settings = self._settings_repo.get()
        with self._lock:
            if settings.llm_backend == LlmBackend.MANAGED_LLAMA:
                self._ensure_llama_server(settings, compute_mode)
            else:
                self._stop_server_locked()

    def translate(
        self,
        text: str,
        source: SupportedLanguage,
        target: SupportedLanguage,
        compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID,
    ) -> TranslationResult:
        trimmed = text.strip()
        if not trimmed:
            return TranslationResult(text="", latency_ms=0)

        settings = self._settings_repo.get()
        system_prompt = _build_system_prompt(source, target, settings.llm_uncensored_slang)

        with self._lock:
            headers: dict[str, str] = {"Content-Type": "application/json"}
            if settings.llm_backend == LlmBackend.MANAGED_LLAMA:
                endpoint = self._ensure_llama_server(settings, compute_mode)
                model_name = Path(self._loaded_key[0]).name if self._loaded_key else "local-gguf"
            else:
                self._stop_server_locked()
                base_raw = settings.llm_api_base_url or settings.llm_backend.default_base_url
                v1_base = normalize_openai_base_url(base_raw)
                endpoint = f"{v1_base}/chat/completions"
                model_name = self._resolve_api_model(v1_base, settings)
                if settings.llm_api_key.strip():
                    headers["Authorization"] = f"Bearer {settings.llm_api_key.strip()}"

            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": trimmed},
                ],
                "temperature": 0.2,
                "max_tokens": 160,
                "stream": False,
            }

            t0 = time.perf_counter_ns()
            resp = requests.post(endpoint, json=payload, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            latency_ms = int((time.perf_counter_ns() - t0) // 1_000_000)

            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            cleaned = clean_llm_output(content)
            return TranslationResult(text=cleaned, latency_ms=latency_ms)

    def _stop_server_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._loaded_key = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    @property
    def is_loaded(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    @property
    def runtime_device(self) -> str:
        if self.is_loaded:
            return "GPU" if (self._loaded_key and self._loaded_key[1] > 0) else "CPU"
        if self._settings_repo.get().llm_backend != LlmBackend.MANAGED_LLAMA:
            return "API"
        return "OFF"

    @property
    def server_pid(self) -> int | None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            return proc.pid
        return None

    def release(self) -> None:
        with self._lock:
            self._stop_server_locked()
