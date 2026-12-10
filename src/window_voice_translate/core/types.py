"""Core domain types, enums, and settings dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AudioSourceMode(str, Enum):
    SYSTEM_LOOPBACK = "system_loopback"
    APP_LOOPBACK = "app_loopback"
    MICROPHONE = "microphone"

    @property
    def display_name(self) -> str:
        return {
            AudioSourceMode.SYSTEM_LOOPBACK: "System Output Loopback",
            AudioSourceMode.APP_LOOPBACK: "Per-App Process Loopback",
            AudioSourceMode.MICROPHONE: "Microphone",
        }[self]

    @property
    def short_label(self) -> str:
        return {
            AudioSourceMode.SYSTEM_LOOPBACK: "System",
            AudioSourceMode.APP_LOOPBACK: "App",
            AudioSourceMode.MICROPHONE: "Mic",
        }[self]


class SttEngineType(str, Enum):
    SENSE_VOICE = "sense_voice"
    ZIPFORMER_KO = "zipformer_ko"
    WHISPER_SMALL = "whisper_small"
    WHISPER_TURBO = "whisper_turbo"

    @property
    def display_name(self) -> str:
        return {
            SttEngineType.SENSE_VOICE: "SenseVoice Small (int8)",
            SttEngineType.ZIPFORMER_KO: "Zipformer Korean (KsponSpeech)",
            SttEngineType.WHISPER_SMALL: "Whisper Small",
            SttEngineType.WHISPER_TURBO: "Whisper Large-v3-Turbo",
        }[self]

    @property
    def short_name(self) -> str:
        return {
            SttEngineType.SENSE_VOICE: "SenseVoice",
            SttEngineType.ZIPFORMER_KO: "Zipformer-KO",
            SttEngineType.WHISPER_SMALL: "Whisper-S",
            SttEngineType.WHISPER_TURBO: "Whisper-Turbo",
        }[self]

    @property
    def model_id(self) -> str:
        return {
            SttEngineType.SENSE_VOICE: "sensevoice_small_int8",
            SttEngineType.ZIPFORMER_KO: "zipformer_korean",
            SttEngineType.WHISPER_SMALL: "whisper_small",
            SttEngineType.WHISPER_TURBO: "whisper_turbo",
        }[self]

    @property
    def is_whisper(self) -> bool:
        return self in (SttEngineType.WHISPER_SMALL, SttEngineType.WHISPER_TURBO)


class TranslationEngineType(str, Enum):
    NLLB_FAST = "nllb_fast"
    WHISPER_DIRECT = "whisper_direct"
    LOCAL_LLM = "local_llm"

    @property
    def display_name(self) -> str:
        return {
            TranslationEngineType.NLLB_FAST: "NLLB-200 Fast (CTranslate2)",
            TranslationEngineType.WHISPER_DIRECT: "Whisper Direct -> EN",
            TranslationEngineType.LOCAL_LLM: "Local LLM (Slang/Casual)",
        }[self]

    @property
    def short_name(self) -> str:
        return {
            TranslationEngineType.NLLB_FAST: "NLLB",
            TranslationEngineType.WHISPER_DIRECT: "Whisper-EN",
            TranslationEngineType.LOCAL_LLM: "Local LLM",
        }[self]


class LlmBackend(str, Enum):
    MANAGED_LLAMA = "managed_llama"
    LM_STUDIO = "lm_studio"
    OLLAMA = "ollama"
    CUSTOM_API = "custom_api"

    @property
    def display_name(self) -> str:
        return {
            LlmBackend.MANAGED_LLAMA: "Managed llama-server.exe (Built-in GGUF)",
            LlmBackend.LM_STUDIO: "LM Studio Local API (localhost:1234)",
            LlmBackend.OLLAMA: "Ollama Local API (localhost:11434)",
            LlmBackend.CUSTOM_API: "Custom OpenAI-Compatible API",
        }[self]

    @property
    def default_base_url(self) -> str:
        return {
            LlmBackend.MANAGED_LLAMA: "",
            LlmBackend.LM_STUDIO: "http://localhost:1234/v1",
            LlmBackend.OLLAMA: "http://localhost:11434/v1",
            LlmBackend.CUSTOM_API: "http://localhost:1234/v1",
        }[self]


class ComputeMode(str, Enum):
    AUTO_HYBRID = "auto_hybrid"
    GPU_CUDA = "gpu_cuda"
    CPU_ONLY = "cpu_only"

    @property
    def display_name(self) -> str:
        return {
            ComputeMode.AUTO_HYBRID: "Auto Hybrid (SenseVoice/NLLB CPU + Whisper/LLM GPU)",
            ComputeMode.GPU_CUDA: "Force GPU (CUDA)",
            ComputeMode.CPU_ONLY: "CPU Only (0 GB VRAM)",
        }[self]

    @property
    def short_label(self) -> str:
        return {
            ComputeMode.AUTO_HYBRID: "Hybrid",
            ComputeMode.GPU_CUDA: "GPU",
            ComputeMode.CPU_ONLY: "CPU",
        }[self]


class SupportedLanguage(str, Enum):
    AUTO = "auto"
    KOREAN = "ko"
    ENGLISH = "en"
    JAPANESE = "ja"
    CHINESE = "zh"
    MALAY = "ms"
    INDONESIAN = "id"

    @property
    def display_name(self) -> str:
        return {
            SupportedLanguage.AUTO: "Auto Detect",
            SupportedLanguage.KOREAN: "Korean",
            SupportedLanguage.ENGLISH: "English",
            SupportedLanguage.JAPANESE: "Japanese",
            SupportedLanguage.CHINESE: "Chinese",
            SupportedLanguage.MALAY: "Malay",
            SupportedLanguage.INDONESIAN: "Indonesian",
        }[self]

    @property
    def flores_code(self) -> str | None:
        return {
            SupportedLanguage.AUTO: None,
            SupportedLanguage.KOREAN: "kor_Hang",
            SupportedLanguage.ENGLISH: "eng_Latn",
            SupportedLanguage.JAPANESE: "jpn_Jpan",
            SupportedLanguage.CHINESE: "zho_Hans",
            SupportedLanguage.MALAY: "zsm_Latn",
            SupportedLanguage.INDONESIAN: "ind_Latn",
        }[self]

    @classmethod
    def source_languages(cls) -> list[SupportedLanguage]:
        return [cls.KOREAN, cls.AUTO, cls.JAPANESE, cls.CHINESE, cls.ENGLISH, cls.MALAY, cls.INDONESIAN]

    @classmethod
    def target_languages(cls) -> list[SupportedLanguage]:
        return [cls.ENGLISH, cls.KOREAN, cls.JAPANESE, cls.CHINESE, cls.MALAY, cls.INDONESIAN]


@dataclass(slots=True)
class SttResult:
    text: str
    latency_ms: int
    already_translated_to_english: bool = False
    warning: str | None = None


@dataclass(slots=True)
class TranslationResult:
    text: str
    latency_ms: int


@dataclass(slots=True)
class SubtitleItem:
    id: int
    original_text: str
    romanized_text: str
    translated_text: str
    stt_latency_ms: int
    translation_latency_ms: int


@dataclass(slots=True)
class TranscriptEntry:
    id: int
    timestamp_ms: int
    original_text: str
    romanized_text: str
    translated_text: str
    stt_engine: SttEngineType
    translation_engine: TranslationEngineType
    stt_latency_ms: int
    translation_latency_ms: int
    audio_source: AudioSourceMode


@dataclass(slots=True)
class PipelineState:
    is_overlay_active: bool = False
    is_listening: bool = False
    is_paused: bool = False
    status_message: str = "Idle"
    error_message: str | None = None
    is_silence_warning: bool = False
    is_using_silero_vad: bool = False
    subtitles: list[SubtitleItem] = field(default_factory=list)
    stt_latency_ms: int = 0
    translation_latency_ms: int = 0
    queue_depth: int = 0


@dataclass(slots=True)
class RuntimeResourceSnapshot:
    stt_name: str
    stt_is_on: bool
    stt_device: str
    tr_name: str
    tr_is_on: bool
    tr_device: str
    any_local_model_loaded: bool
    app_ram_mb: float
    app_cpu_percent: float


@dataclass(slots=True)
class AppSettings:
    source_language: SupportedLanguage = SupportedLanguage.KOREAN
    target_language: SupportedLanguage = SupportedLanguage.ENGLISH
    stt_engine: SttEngineType = SttEngineType.SENSE_VOICE
    translation_engine: TranslationEngineType = TranslationEngineType.NLLB_FAST
    audio_source: AudioSourceMode = AudioSourceMode.SYSTEM_LOOPBACK
    compute_mode: ComputeMode = ComputeMode.AUTO_HYBRID
    output_device_index: int | None = None
    input_device_index: int | None = None
    target_app_pid: int | None = None
    target_app_name: str = ""
    vad_min_silence_sec: float = 0.35
    vad_max_chunk_sec: float = 6.0
    overlay_max_utterances: int = 2
    overlay_opacity: float = 0.84
    overlay_font_size: int = 18
    show_original: bool = True
    show_romanization: bool = True
    show_latency_badge: bool = True
    overlay_x: int = 180
    overlay_y: int = 720
    overlay_width: int = 860
    overlay_height: int = 220
    llm_backend: LlmBackend = LlmBackend.MANAGED_LLAMA
    llm_model_id: str = "llm_qwen25_3b"
    llm_custom_gguf_path: str = ""
    llm_uncensored_slang: bool = True
    llm_api_base_url: str = "http://localhost:1234/v1"
    llm_api_model: str = ""
    llm_api_key: str = ""
    ollama_enabled: bool = False
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
