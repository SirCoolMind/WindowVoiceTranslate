"""Entry point for python -m window_voice_translate."""

from __future__ import annotations

import sys

from window_voice_translate.core.cuda_env import configure_environment


def main() -> int:
    configure_environment()
    from window_voice_translate.ui.app import run_app

    return run_app()


if __name__ == "__main__":
    sys.exit(main())
