"""Thread-safe transcript history store with TXT and SRT export."""

from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path

from window_voice_translate.core.types import (
    AudioSourceMode,
    SttEngineType,
    TranscriptEntry,
    TranslationEngineType,
)


def _format_srt_timestamp(ms: int) -> str:
    ms = max(0, ms)
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


class TranscriptStore:
    def __init__(self, max_entries: int = 2000) -> None:
        self._lock = threading.RLock()
        self._entries: list[TranscriptEntry] = []
        self._next_id = 1
        self._max_entries = max_entries

    def add(
        self,
        original_text: str,
        romanized_text: str,
        translated_text: str,
        stt_engine: SttEngineType,
        translation_engine: TranslationEngineType,
        stt_latency_ms: int,
        translation_latency_ms: int,
        audio_source: AudioSourceMode,
    ) -> TranscriptEntry:
        with self._lock:
            entry = TranscriptEntry(
                id=self._next_id,
                timestamp_ms=int(time.time() * 1000),
                original_text=original_text,
                romanized_text=romanized_text,
                translated_text=translated_text,
                stt_engine=stt_engine,
                translation_engine=translation_engine,
                stt_latency_ms=stt_latency_ms,
                translation_latency_ms=translation_latency_ms,
                audio_source=audio_source,
            )
            self._next_id += 1
            self._entries.append(entry)
            if len(self._entries) > self._max_entries:
                self._entries = self._entries[-self._max_entries :]
            return entry

    def list_all(self, query: str = "") -> list[TranscriptEntry]:
        q = query.strip().lower()
        with self._lock:
            items = list(reversed(self._entries))
        if not q:
            return items
        return [
            e
            for e in items
            if q in e.original_text.lower()
            or q in e.romanized_text.lower()
            or q in e.translated_text.lower()
        ]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def export_txt(self, path: Path) -> None:
        with self._lock:
            items = list(self._entries)
        lines: list[str] = []
        for e in items:
            ts = datetime.fromtimestamp(e.timestamp_ms / 1000.0).strftime("%H:%M:%S")
            lines.append(
                f"[{ts}] ({e.stt_engine.short_name} {e.stt_latency_ms}ms -> "
                f"{e.translation_engine.short_name} {e.translation_latency_ms}ms)"
            )
            if e.original_text:
                lines.append(f"  KO: {e.original_text}")
            if e.romanized_text:
                lines.append(f"  RO: {e.romanized_text}")
            lines.append(f"  TR: {e.translated_text}")
            lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")

    def export_srt(self, path: Path) -> None:
        with self._lock:
            items = list(self._entries)
        if not items:
            path.write_text("", encoding="utf-8")
            return
        t0 = items[0].timestamp_ms
        blocks: list[str] = []
        for idx, e in enumerate(items, start=1):
            start_ms = e.timestamp_ms - t0
            end_ms = (
                items[idx].timestamp_ms - t0
                if idx < len(items)
                else start_ms + 3000
            )
            end_ms = max(start_ms + 800, min(end_ms, start_ms + 8000))
            body = []
            if e.original_text:
                body.append(e.original_text)
            if e.translated_text:
                body.append(e.translated_text)
            blocks.append(
                f"{idx}\n{_format_srt_timestamp(start_ms)} --> {_format_srt_timestamp(end_ms)}\n"
                + "\n".join(body)
            )
        path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
