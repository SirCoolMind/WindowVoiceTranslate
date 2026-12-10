"""Silero VAD segmentation (with RMS fallback) and audio gain normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sherpa_onnx

from window_voice_translate.audio.capture import TARGET_SAMPLE_RATE


def normalize_segment(samples: np.ndarray) -> np.ndarray:
    """Exact port of Android TranslationPipeline.normalizeSegment."""
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak < 0.005 or peak >= 0.75:
        return samples.astype(np.float32, copy=False)
    gain = min(0.85 / peak, 6.0)
    normalized = np.clip(samples.astype(np.float32, copy=False) * gain, -1.0, 1.0)
    return np.ascontiguousarray(normalized, dtype=np.float32)


class VadSegmenter:
    """Silero VAD via sherpa-onnx with RMS energy fallback when model isn't downloaded."""

    def __init__(
        self,
        silero_model_path: Path | str | None,
        min_silence_duration_sec: float = 0.35,
        max_speech_duration_sec: float = 6.0,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> None:
        self.sample_rate = sample_rate
        self.min_silence_duration_sec = max(0.2, min(2.0, float(min_silence_duration_sec)))
        self.max_speech_duration_sec = max(2.0, min(15.0, float(max_speech_duration_sec)))
        self._vad: sherpa_onnx.VoiceActivityDetector | None = None
        self.is_using_silero = False

        # Fallback energy-VAD state
        self._fallback_chunks: list[np.ndarray] = []
        self._fallback_len = 0
        self._fallback_speaking = False
        self._fallback_silent_samples = 0

        if silero_model_path and Path(silero_model_path).is_file():
            silero_cfg = sherpa_onnx.SileroVadModelConfig(
                model=str(silero_model_path),
                threshold=0.45,
                min_silence_duration=self.min_silence_duration_sec,
                min_speech_duration=0.25,
                window_size=512,
                max_speech_duration=self.max_speech_duration_sec,
            )
            vad_cfg = sherpa_onnx.VadModelConfig(
                silero_vad=silero_cfg,
                sample_rate=sample_rate,
                num_threads=1,
                provider="cpu",
                debug=False,
            )
            self._vad = sherpa_onnx.VoiceActivityDetector(
                vad_cfg,
                buffer_size_in_seconds=max(30.0, self.max_speech_duration_sec * 4.0),
            )
            self.is_using_silero = True

    def accept_samples(self, samples: np.ndarray) -> list[np.ndarray]:
        if samples.size == 0:
            return []
        if self._vad is not None:
            self._vad.accept_waveform(samples.tolist())
            return self._drain_vad()
        return self._process_fallback(samples)

    def flush(self) -> list[np.ndarray]:
        if self._vad is not None:
            self._vad.flush()
            return self._drain_vad()

        segments: list[np.ndarray] = []
        if self._fallback_len >= self.sample_rate // 3:
            segments.append(np.concatenate(self._fallback_chunks).astype(np.float32, copy=False))
        self._fallback_chunks.clear()
        self._fallback_len = 0
        self._fallback_speaking = False
        self._fallback_silent_samples = 0
        return segments

    def release(self) -> None:
        self._vad = None
        self._fallback_chunks.clear()
        self._fallback_len = 0

    def _drain_vad(self) -> list[np.ndarray]:
        assert self._vad is not None
        min_len = self.sample_rate // 4
        segments: list[np.ndarray] = []
        while not self._vad.empty():
            seg = self._vad.front
            arr = np.asarray(seg.samples, dtype=np.float32)
            self._vad.pop()
            if arr.size >= min_len:
                segments.append(arr)
        return segments

    def _process_fallback(self, samples: np.ndarray) -> list[np.ndarray]:
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        is_voice = rms > 0.012
        max_samples = int(self.max_speech_duration_sec * self.sample_rate)
        silence_limit = int(self.min_silence_duration_sec * self.sample_rate)
        out: list[np.ndarray] = []

        if is_voice:
            self._fallback_speaking = True
            self._fallback_silent_samples = 0
            self._fallback_chunks.append(samples.copy())
            self._fallback_len += samples.size
        elif self._fallback_speaking:
            self._fallback_chunks.append(samples.copy())
            self._fallback_len += samples.size
            self._fallback_silent_samples += samples.size
            if self._fallback_silent_samples >= silence_limit:
                if self._fallback_len >= self.sample_rate // 3:
                    out.append(np.concatenate(self._fallback_chunks).astype(np.float32, copy=False))
                self._fallback_chunks.clear()
                self._fallback_len = 0
                self._fallback_speaking = False
                self._fallback_silent_samples = 0

        if self._fallback_len >= max_samples:
            out.append(np.concatenate(self._fallback_chunks).astype(np.float32, copy=False))
            self._fallback_chunks.clear()
            self._fallback_len = 0
            self._fallback_silent_samples = 0

        return out
