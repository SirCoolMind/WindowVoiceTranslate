@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m window_voice_translate
) else (
    echo Virtual environment not found. Run: uv venv --python 3.12 ^&^& uv pip install -e .
    pause
)
