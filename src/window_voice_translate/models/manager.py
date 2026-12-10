"""Model downloader, verifier, disk-usage tracker, and local GGUF importer."""

from __future__ import annotations

import os
import re
import shutil
import tarfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests

from window_voice_translate import MODELS_DIR
from window_voice_translate.core.cuda_env import configure_environment
from window_voice_translate.models.catalog import (
    ALL_MODELS,
    LLAMA_SERVER_ID,
    LLM_GEMMA3_4B_ID,
    LLM_QWEN25_3B_ID,
    MODEL_BY_ID,
    NLLB_200_ID,
    SENSEVOICE_ID,
    SILERO_VAD_ID,
    WHISPER_SMALL_ID,
    WHISPER_TURBO_ID,
    ZIPFORMER_KO_ID,
    ModelSpec,
)

ProgressCallback = Callable[[int, int, str], None]


@dataclass(slots=True)
class ModelStatus:
    spec: ModelSpec
    is_ready: bool
    disk_bytes: int
    resolved_path: str | None = None


class DownloadCancelled(RuntimeError):
    """Raised when the user cancels an active model download."""


class ModelManager:
    def __init__(self, root_dir: Path = MODELS_DIR) -> None:
        configure_environment()
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def model_dir(self, model_id: str) -> Path:
        spec = MODEL_BY_ID[model_id]
        return self.root_dir / spec.subdir

    def is_model_ready(self, model_id: str) -> bool:
        return self.resolve_model_path(model_id) is not None

    def resolve_model_path(self, model_id: str) -> Path | None:
        d = self.model_dir(model_id)
        if not d.exists():
            return None

        if model_id == SILERO_VAD_ID:
            p = d / "silero_vad.onnx"
            return p if p.is_file() and p.stat().st_size > 10_000 else None

        if model_id == SENSEVOICE_ID:
            model = self._find_first(d, ["model.int8.onnx", "model.onnx"])
            tokens = self._find_first(d, ["tokens.txt"])
            return model.parent if (model and tokens) else None

        if model_id == ZIPFORMER_KO_ID:
            files = self.resolve_zipformer_files()
            return Path(files["encoder"]).parent if files else None

        if model_id in (WHISPER_SMALL_ID, WHISPER_TURBO_ID):
            p = d / "model.bin"
            return d if p.is_file() and p.stat().st_size > 1_000_000 else None

        if model_id == NLLB_200_ID:
            model_bin = d / "model.bin"
            sp_model = d / "sentencepiece.bpe.model"
            return d if (model_bin.is_file() and sp_model.is_file()) else None

        if model_id == LLAMA_SERVER_ID:
            exe = self._find_first(d, ["llama-server.exe"])
            return exe if exe else None

        if model_id in (LLM_QWEN25_3B_ID, LLM_GEMMA3_4B_ID):
            spec = MODEL_BY_ID[model_id]
            if spec.hf_filename:
                p = d / spec.hf_filename
                if p.is_file() and p.stat().st_size > 10_000_000:
                    return p
            return None

        return None

    def resolve_silero_vad_path(self) -> Path | None:
        return self.resolve_model_path(SILERO_VAD_ID)

    def resolve_sensevoice_files(self) -> dict[str, Path] | None:
        d = self.model_dir(SENSEVOICE_ID)
        model = self._find_first(d, ["model.int8.onnx", "model.onnx"])
        tokens = self._find_first(d, ["tokens.txt"])
        if model and tokens:
            return {"model": model, "tokens": tokens}
        return None

    def resolve_zipformer_files(self) -> dict[str, Path] | None:
        d = self.model_dir(ZIPFORMER_KO_ID)
        if not d.exists():
            return None
        encoder = self._find_glob(d, "encoder*.onnx")
        decoder = self._find_glob(d, "decoder*.onnx")
        joiner = self._find_glob(d, "joiner*.onnx")
        tokens = self._find_first(d, ["tokens.txt"])
        if encoder and decoder and joiner and tokens:
            return {
                "encoder": encoder,
                "decoder": decoder,
                "joiner": joiner,
                "tokens": tokens,
            }
        return None

    def resolve_llama_server_exe(self) -> Path | None:
        return self.resolve_model_path(LLAMA_SERVER_ID)

    def list_local_gguf_files(self) -> list[Path]:
        llm_dir = self.root_dir / "llm"
        if not llm_dir.exists():
            return []
        return sorted(llm_dir.glob("*.gguf"), key=lambda p: p.name.lower())

    def resolve_llm_gguf(self, preferred_id: str, custom_path: str = "") -> Path | None:
        if custom_path:
            cp = Path(custom_path)
            if cp.is_file():
                return cp
        if preferred_id in MODEL_BY_ID:
            resolved = self.resolve_model_path(preferred_id)
            if resolved and resolved.is_file():
                return resolved
        for fallback_id in (LLM_QWEN25_3B_ID, LLM_GEMMA3_4B_ID):
            resolved = self.resolve_model_path(fallback_id)
            if resolved and resolved.is_file():
                return resolved
        local_files = self.list_local_gguf_files()
        return local_files[0] if local_files else None

    def get_all_statuses(self) -> list[ModelStatus]:
        out: list[ModelStatus] = []
        for spec in ALL_MODELS:
            resolved = self.resolve_model_path(spec.id)
            if spec.download_type == "hf_file" and spec.hf_filename:
                fp = self.model_dir(spec.id) / spec.hf_filename
                size = fp.stat().st_size if fp.is_file() else 0
            else:
                size = self._dir_size(self.model_dir(spec.id))
            out.append(
                ModelStatus(
                    spec=spec,
                    is_ready=resolved is not None,
                    disk_bytes=size,
                    resolved_path=str(resolved) if resolved else None,
                )
            )
        return out

    def import_local_gguf(self, src_path: Path) -> Path:
        if not src_path.is_file():
            raise FileNotFoundError(f"File not found: {src_path}")
        dest_dir = self.root_dir / "llm"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src_path.name
        if src_path.resolve() != dest.resolve():
            shutil.copy2(src_path, dest)
        return dest

    def delete_model(self, model_id: str) -> None:
        spec = MODEL_BY_ID[model_id]
        target_dir = self.model_dir(model_id)
        if spec.download_type == "hf_file" and spec.hf_filename:
            fp = target_dir / spec.hf_filename
            if fp.exists():
                fp.unlink()
        else:
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)

    def download_model(
        self,
        model_id: str,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        llama_cpu_fallback: bool = False,
    ) -> Path:
        spec = MODEL_BY_ID[model_id]
        target_dir = self.model_dir(model_id)
        target_dir.mkdir(parents=True, exist_ok=True)

        def emit(done: int, total: int, msg: str) -> None:
            if cancel_event and cancel_event.is_set():
                raise DownloadCancelled("Download cancelled")
            if progress_cb:
                progress_cb(done, total, msg)

        if spec.download_type == "direct_file":
            assert spec.url
            filename = Path(spec.url).name
            dest = target_dir / filename
            self._stream_download(spec.url, dest, emit, cancel_event, label=spec.name)

        elif spec.download_type == "tar_bz2":
            assert spec.url
            archive_path = target_dir / f"{spec.id}.tar.bz2"
            self._stream_download(spec.url, archive_path, emit, cancel_event, label=spec.name)
            emit(0, 0, f"Extracting {spec.name}...")
            self._extract_tar_bz2_flat(archive_path, target_dir)
            archive_path.unlink(missing_ok=True)

        elif spec.download_type == "hf_snapshot":
            assert spec.hf_repo
            self._download_hf_snapshot(spec.hf_repo, target_dir, emit, cancel_event, spec.name)

        elif spec.download_type == "hf_file":
            assert spec.hf_repo and spec.hf_filename
            url = f"https://huggingface.co/{spec.hf_repo}/resolve/main/{spec.hf_filename}"
            dest = target_dir / spec.hf_filename
            self._stream_download(url, dest, emit, cancel_event, label=spec.name)

        elif spec.download_type == "llama_cuda_github":
            self._download_llama_server(
                target_dir, emit, cancel_event, cpu_fallback=llama_cpu_fallback
            )
        else:
            raise ValueError(f"Unsupported download_type: {spec.download_type}")

        resolved = self.resolve_model_path(model_id)
        if resolved is None:
            raise RuntimeError(f"Download finished but verification failed for {spec.name}")
        emit(1, 1, f"{spec.name} ready")
        return resolved

    def _stream_download(
        self,
        url: str,
        dest: Path,
        emit: ProgressCallback,
        cancel_event: threading.Event | None,
        label: str,
    ) -> None:
        tmp = dest.with_suffix(dest.suffix + ".part")
        headers = {"User-Agent": "WindowVoiceTranslate/0.1"}
        try:
            with requests.get(
                url, stream=True, timeout=(15, 30), headers=headers, allow_redirects=True
            ) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", "0") or 0)
                downloaded = 0
                emit(0, total, f"Downloading {label}...")
                last_emit = time.monotonic()
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if cancel_event and cancel_event.is_set():
                            raise DownloadCancelled("Download cancelled")
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - last_emit >= 0.08 or (total > 0 and downloaded >= total):
                            emit(downloaded, total, f"Downloading {label}...")
                            last_emit = now
            tmp.replace(dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _extract_tar_bz2_flat(self, archive_path: Path, target_dir: Path) -> None:
        extract_tmp = target_dir / "_extract_tmp"
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp, ignore_errors=True)
        extract_tmp.mkdir(parents=True, exist_ok=True)
        try:
            with tarfile.open(archive_path, "r:bz2") as tf:
                tf.extractall(extract_tmp, filter="data")
            # Move inner files up if archive contains a single root folder
            items = list(extract_tmp.iterdir())
            source_root = items[0] if (len(items) == 1 and items[0].is_dir()) else extract_tmp
            for item in source_root.iterdir():
                dest = target_dir / item.name
                if dest.exists():
                    if dest.is_dir():
                        shutil.rmtree(dest, ignore_errors=True)
                    else:
                        dest.unlink()
                shutil.move(str(item), str(dest))
        finally:
            shutil.rmtree(extract_tmp, ignore_errors=True)

    def _download_hf_snapshot(
        self,
        repo_id: str,
        target_dir: Path,
        emit: ProgressCallback,
        cancel_event: threading.Event | None,
        label: str,
    ) -> None:
        from huggingface_hub import HfApi

        emit(0, 0, f"Fetching file list for {label}...")
        api = HfApi()
        info = api.model_info(repo_id=repo_id, files_metadata=True)
        siblings = info.siblings or []
        wanted = [
            s
            for s in siblings
            if not s.rfilename.startswith(".")
            and s.rfilename.lower() not in ("readme.md", ".gitattributes")
        ]
        total_all = sum((s.size or 0) for s in wanted)
        done_all = 0
        for s in wanted:
            if cancel_event and cancel_event.is_set():
                raise DownloadCancelled("Download cancelled")
            rel = s.rfilename
            dest = target_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file() and s.size and dest.stat().st_size == s.size:
                done_all += s.size
                emit(done_all, total_all, f"Verified {rel}")
                continue
            url = f"https://huggingface.co/{repo_id}/resolve/main/{rel}"

            def sub_emit(d: int, t: int, _msg: str, base: int = done_all, fname: str = rel) -> None:
                emit(base + d, total_all or t, f"{label}: {fname}")

            self._stream_download(url, dest, sub_emit, cancel_event, label=rel)
            done_all += s.size or dest.stat().st_size

    def _download_llama_server(
        self,
        target_dir: Path,
        emit: ProgressCallback,
        cancel_event: threading.Event | None,
        cpu_fallback: bool = False,
    ) -> None:
        emit(0, 0, "Checking latest llama.cpp Windows release...")
        headers = {"User-Agent": "WindowVoiceTranslate/0.1"}
        resp = requests.get(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
            timeout=20,
            headers=headers,
        )
        resp.raise_for_status()
        releases = resp.json()

        chosen_assets: list[dict] = []
        for rel in releases:
            assets = rel.get("assets") or []
            if cpu_fallback:
                cpu_zip = next(
                    (a for a in assets if re.match(r"llama-.*-bin-win-cpu-x64\.zip$", a["name"])),
                    None,
                )
                if cpu_zip:
                    chosen_assets = [cpu_zip]
                    break
            else:
                for cuda_ver in (r"12\.4", r"13\.5"):
                    llama_zip = next(
                        (
                            a
                            for a in assets
                            if re.match(rf"llama-.*-bin-win-cuda-{cuda_ver}-x64\.zip$", a["name"])
                        ),
                        None,
                    )
                    cudart_zip = next(
                        (
                            a
                            for a in assets
                            if re.match(rf"cudart-llama-bin-win-cuda-{cuda_ver}-x64\.zip$", a["name"])
                        ),
                        None,
                    )
                    if llama_zip and cudart_zip:
                        chosen_assets = [llama_zip, cudart_zip]
                        break
                if chosen_assets:
                    break

        if not chosen_assets:
            raise RuntimeError("Could not find Windows CUDA/CPU release assets on ggml-org/llama.cpp")

        total_bytes = sum(int(a.get("size", 0)) for a in chosen_assets)
        done_base = 0
        for asset in chosen_assets:
            zip_path = target_dir / asset["name"]

            def sub_emit(d: int, t: int, _msg: str, base: int = done_base, nm: str = asset["name"]) -> None:
                emit(base + d, total_bytes or t, f"Downloading {nm}...")

            self._stream_download(
                asset["browser_download_url"],
                zip_path,
                sub_emit,
                cancel_event,
                label=asset["name"],
            )
            emit(done_base + int(asset.get("size", 0)), total_bytes, f"Extracting {asset['name']}...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    # Flatten into target_dir so llama-server.exe sits beside cudart DLLs
                    out_name = os.path.basename(member.filename)
                    if not out_name:
                        continue
                    out_file = target_dir / out_name
                    with zf.open(member, "r") as src, open(out_file, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            zip_path.unlink(missing_ok=True)
            done_base += int(asset.get("size", 0))

    @staticmethod
    def _find_first(root: Path, names: list[str]) -> Path | None:
        if not root.exists():
            return None
        for name in names:
            direct = root / name
            if direct.is_file():
                return direct
        for name in names:
            for p in root.rglob(name):
                if p.is_file():
                    return p
        return None

    @staticmethod
    def _find_glob(root: Path, pattern: str) -> Path | None:
        if not root.exists():
            return None
        matches = sorted(root.rglob(pattern))
        for m in matches:
            if m.is_file() and "int8" in m.name:
                return m
        for m in matches:
            if m.is_file():
                return m
        return None

    @staticmethod
    def _dir_size(path: Path) -> int:
        if not path.exists():
            return 0
        total = 0
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total
