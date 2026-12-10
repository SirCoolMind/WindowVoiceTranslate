"""Catalog of downloadable local VAD, STT, Translation, and LLM models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ModelKind(str, Enum):
    VAD = "vad"
    SENSE_VOICE = "sense_voice"
    ZIPFORMER_KO = "zipformer_ko"
    WHISPER = "whisper"
    NLLB = "nllb"
    LLAMA_SERVER = "llama_server"
    LLM_GGUF = "llm_gguf"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    id: str
    name: str
    kind: ModelKind
    size_label: str
    description: str
    download_type: str  # "direct_file", "tar_bz2", "hf_snapshot", "hf_file", "llama_cuda_github"
    url: str | None = None
    hf_repo: str | None = None
    hf_filename: str | None = None
    subdir: str = ""
    supports_local_import: bool = False


SILERO_VAD_ID = "silero_vad"
SENSEVOICE_ID = "sensevoice_small_int8"
ZIPFORMER_KO_ID = "zipformer_korean"
WHISPER_SMALL_ID = "whisper_small"
WHISPER_TURBO_ID = "whisper_turbo"
NLLB_200_ID = "nllb_200_600m"
LLAMA_SERVER_ID = "llama_server_cuda"
LLM_QWEN25_3B_ID = "llm_qwen25_3b"
LLM_GEMMA3_4B_ID = "llm_gemma3_4b"

ALL_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id=SILERO_VAD_ID,
        name="Silero VAD",
        kind=ModelKind.VAD,
        size_label="~2 MB",
        description="Voice activity detector tuned for ~0.35s silence threshold.",
        download_type="direct_file",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        subdir="silero_vad",
    ),
    ModelSpec(
        id=SENSEVOICE_ID,
        name="SenseVoice Small (int8, 2024-07-17)",
        kind=ModelKind.SENSE_VOICE,
        size_label="~156 MB",
        description="Official FunAudioLLM multilingual model (KO/JA/ZH/EN). Fast CPU STT.",
        download_type="tar_bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
        subdir="sensevoice_small_int8",
    ),
    ModelSpec(
        id=ZIPFORMER_KO_ID,
        name="Zipformer Korean (KsponSpeech)",
        kind=ModelKind.ZIPFORMER_KO,
        size_label="~315 MB",
        description="Korean-only transducer trained on spontaneous Korean speech.",
        download_type="tar_bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-korean-2024-06-24.tar.bz2",
        subdir="zipformer_korean",
    ),
    ModelSpec(
        id=WHISPER_SMALL_ID,
        name="Whisper Small (CTranslate2)",
        kind=ModelKind.WHISPER,
        size_label="~480 MB",
        description="Fast Whisper model on RTX 4050 CUDA (~0.5 GB VRAM). Direct-to-EN ready.",
        download_type="hf_snapshot",
        hf_repo="Systran/faster-whisper-small",
        subdir="whisper_small",
    ),
    ModelSpec(
        id=WHISPER_TURBO_ID,
        name="Whisper Large-v3-Turbo (CTranslate2)",
        kind=ModelKind.WHISPER,
        size_label="~1.6 GB",
        description="Best accuracy for fast Korean streamers & slang on RTX 4050 CUDA.",
        download_type="hf_snapshot",
        hf_repo="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        subdir="whisper_turbo",
    ),
    ModelSpec(
        id=NLLB_200_ID,
        name="NLLB-200 Distilled 600M (int8)",
        kind=ModelKind.NLLB,
        size_label="~620 MB",
        description="Fast offline CTranslate2 baseline covering KO/EN/JA/ZH/MS/ID.",
        download_type="hf_snapshot",
        hf_repo="JustFrederik/nllb-200-distilled-600M-ct2-int8",
        subdir="nllb_200_600m",
    ),
    ModelSpec(
        id=LLAMA_SERVER_ID,
        name="llama.cpp CUDA Server (Windows x64)",
        kind=ModelKind.LLAMA_SERVER,
        size_label="~180 MB",
        description="Official llama-server.exe + CUDA runtime DLLs for local GGUF translation.",
        download_type="llama_cuda_github",
        url="https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
        subdir="llama_server",
    ),
    ModelSpec(
        id=LLM_QWEN25_3B_ID,
        name="Qwen2.5-3B-Instruct (Q4_K_M GGUF)",
        kind=ModelKind.LLM_GGUF,
        size_label="~2.1 GB",
        description="Default local LLM for casual Korean, idol speech, and uncensored slang.",
        download_type="hf_file",
        hf_repo="Qwen/Qwen2.5-3B-Instruct-GGUF",
        hf_filename="qwen2.5-3b-instruct-q4_k_m.gguf",
        subdir="llm",
        supports_local_import=True,
    ),
    ModelSpec(
        id=LLM_GEMMA3_4B_ID,
        name="Gemma-3-4B-it (Q4_K_M GGUF)",
        kind=ModelKind.LLM_GGUF,
        size_label="~2.5 GB",
        description="Optional alternative local LLM for nuanced conversational translation.",
        download_type="hf_file",
        hf_repo="bartowski/google_gemma-3-4b-it-GGUF",
        hf_filename="google_gemma-3-4b-it-Q4_K_M.gguf",
        subdir="llm",
        supports_local_import=True,
    ),
)

MODEL_BY_ID: dict[str, ModelSpec] = {m.id: m for m in ALL_MODELS}
