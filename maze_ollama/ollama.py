from __future__ import annotations

import shutil
import subprocess
import time
from urllib import request


def ensure_running(host: str = "http://localhost:11434", timeout: float = 10) -> None:
    """Start the local Ollama server when it is not already responding."""
    if _is_running(host):
        return

    executable = shutil.which("ollama")
    if not executable:
        raise RuntimeError("The ollama command was not found; install Ollama first")

    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(
        [executable, "serve"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _is_running(host):
            return
        time.sleep(0.25)
    raise RuntimeError(f"Ollama startup timed out; make sure {host} is reachable")


def _is_running(host: str, timeout: float = 1) -> bool:
    try:
        with request.urlopen(host.rstrip("/") + "/api/tags", timeout=timeout):
            return True
    except Exception:
        return False
