"""Running yt-dlp and FFmpeg."""

import os
import signal
import subprocess
import time
import uuid
from pathlib import Path
from typing import List, Optional


def work_folder(parent: Path, prefix: str) -> Path:
    """
    A new folder for the files of one job. Python's own tempfile makes folders that other accounts of a
    Windows computer cannot open, and a clip that is moved out of one would stay closed to them.
    """
    folder = Path(parent).resolve() / f"{prefix}{uuid.uuid4().hex[:12]}"
    folder.mkdir(parents=True)
    return folder


def _kill(process: subprocess.Popen):
    """End a program together with anything it started, such as the FFmpeg that yt-dlp uses."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.kill()
    process.communicate()


def run(cmd: List[str], timeout: float, stop_event=None, cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    """
    Run a program and read what it says as UTF-8, whatever language the computer uses.

    Ends the program at once if `stop_event` is set (InterruptedError), or after `timeout` seconds
    (subprocess.TimeoutExpired).
    """
    def check_stopped():
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Job cancelled by user")

    check_stopped()
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        cwd=cwd,
        env={**os.environ, "PYTHONUTF8": "1"},
        start_new_session=os.name != "nt",
    )
    give_up = time.monotonic() + timeout
    try:
        while True:
            try:
                out, err = process.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                check_stopped()
                if time.monotonic() > give_up:
                    raise subprocess.TimeoutExpired(cmd, timeout)
    except BaseException:
        _kill(process)
        raise
    check_stopped()  # a quick step can be done before the stop was noticed
    return subprocess.CompletedProcess(cmd, process.returncode, out, err)
