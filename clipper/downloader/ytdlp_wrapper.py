"""yt-dlp wrapper for downloading YouTube videos."""

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional

from ..utils import get_logger, validate_youtube_url, extract_video_id
from ..utils.process import run

logger = get_logger(__name__)

RESOLUTIONS = ["2160", "1440", "1080", "720", "480", "360", "240", "144"]

# What yt-dlp says -> what the person can do about it
PROBLEMS = [
    (r"not a bot", "YouTube wants proof that this network is not a robot, so it did not hand over the video. "
                   "Try again later or on another network, or save the video yourself and use it as a local file."),
    (r"confirm your age|age.restricted|inappropriate for some users", "This video is age-restricted, and YouTube only gives those to people who are signed in."),
    (r"private video", "This video is private."),
    (r"members.only|join this channel", "This video is only for members of the channel."),
    (r"in your country|geo.?restrict", "This video is blocked in your country."),
    (r"premieres in|live event will begin|is not yet available", "This video has not started yet."),
    (r"HTTP Error 429|too many requests", "YouTube says there were too many requests from this network. Wait a while and try again."),
    (r"getaddrinfo|failed to resolve|name resolution|unable to connect|connection (was |attempt |to .* )?(failed|refused|reset|aborted|timed)|"
     r"timed out|unreachable|WinError 100\d\d|failed to establish", "YouTube could not be reached. Check the internet connection and try again."),
    (r"HTTP Error 403|requested format is not available|only images are available|nsig|challenge solving",
     "YouTube refused the download. If this keeps happening, yt-dlp is out of date: run  pip install -U yt-dlp  and install Deno (https://deno.com), which it uses for YouTube."),
    (r"video unavailable|has been removed|is not available|terminated", "This video is not available on YouTube any more."),
]

# Problems that are often gone a moment later
PASSING = r"HTTP Error (403|5\d\d)|timed out|connection|getaddrinfo|failed to resolve|incomplete|bytes read"
RETRY_PAUSE = 3  # seconds


@dataclass
class DownloadResult:
    """Result of a video download."""
    video_path: Path
    subtitle_path: Optional[Path]
    video_id: str
    title: str
    duration: float
    description: str
    thumbnail_url: Optional[str] = None
    folder: Optional[Path] = None  # holds everything above; delete it when done


class DownloadError(Exception):
    """Custom exception for download errors."""
    pass


def ytdlp_command() -> List[str]:
    """How to start yt-dlp. The copy installed next to ClipperVX is used even when it is not on the PATH."""
    if importlib.util.find_spec("yt_dlp"):
        return [sys.executable, "-m", "yt_dlp"]
    found = shutil.which("yt-dlp")
    if not found:
        raise DownloadError("yt-dlp is not installed. Run  pip install yt-dlp")
    return [found]


def explain(stderr: str) -> str:
    """The reason yt-dlp failed, in words that help."""
    errors = [line for line in (stderr or "").splitlines() if line.startswith("ERROR:")]
    said = errors[-1] if errors else (stderr or "").strip()[-300:]
    said = re.sub(r"^ERROR:\s*(\[[^\]]+\]\s*)?([\w-]{11}:\s*)?", "", said)
    said = re.split(r"[;.,]?\s*(?:please report this issue|\(caused by|Use --cookies|See\s+https?://)", said, flags=re.IGNORECASE)[0].strip()
    for pattern, meaning in PROBLEMS:
        if re.search(pattern, "\n".join(errors) or said, re.IGNORECASE):
            return f"{meaning} (yt-dlp said: {said[:200]})"
    return said[:300] or "yt-dlp stopped without saying why"


def link(video_id: str) -> str:
    """The video by itself. A link copied from a playlist would bring the whole playlist."""
    return f"https://www.youtube.com/watch?v={video_id}"


def fetch_info(url: str, stop_event=None) -> dict:
    """Everything YouTube says about one video, without downloading it."""
    video_id = extract_video_id(url)
    if not validate_youtube_url(url) or not video_id:
        raise DownloadError(f"Invalid YouTube URL: {url}")

    try:
        result = run(
            [*ytdlp_command(), "--dump-json", "--no-download", "--no-playlist", "--socket-timeout", "30", link(video_id)],
            timeout=180, stop_event=stop_event,
        )
    except subprocess.TimeoutExpired:
        raise DownloadError("YouTube took too long to answer. Check the internet connection and try again.")
    if result.returncode != 0:
        raise DownloadError(explain(result.stderr))
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        raise DownloadError("YouTube's answer could not be read. Update yt-dlp with  pip install -U yt-dlp")


def pick_captions(info: dict) -> Optional[str]:
    """
    The caption track in the language that is spoken, or None when Whisper has to listen instead.

    YouTube also offers machine translations of every video. Those do not match what is said.
    """
    written = [code for code in info.get("subtitles") or {} if code != "live_chat"]
    automatic = list(info.get("automatic_captions") or {})
    originals = [code for code in automatic if code.endswith("-orig")]

    spoken = (info.get("language") or (originals[0] if originals else "")).split("-")[0].lower()
    if not spoken:
        english = [code for code in written if code.split("-")[0] == "en"]
        return english[0] if english else written[0] if len(written) == 1 else None
    same = [code for code in written if code.split("-")[0].lower() == spoken]
    if same:
        return min(same, key=len)
    if f"{spoken}-orig" in automatic:
        return f"{spoken}-orig"
    return spoken if info.get("language") and spoken in automatic and not originals and not written else None


class YouTubeDownloader:
    """Downloads YouTube videos using yt-dlp."""
    
    def __init__(self, temp_dir: Path, width: int = 1080):
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.width = width  # of the finished clips
    
    def download(self, url: str, quality: str = "best", stop_event=None) -> DownloadResult:
        """
        Download video with specified quality and optional subtitles.
        
        Args:
            url: YouTube URL
            quality: Quality format ID, a height such as 720, or 'best' (default)
            stop_event: Optional threading.Event that ends the download
            
        Returns:
            DownloadResult with paths and metadata. The caller deletes its folder when done.
            
        Raises:
            DownloadError: If download fails
        """
        info = fetch_info(url, stop_event)
        self._check_downloadability(info)
        
        video_id = extract_video_id(url)
        logger.info(f"Downloading video: {video_id} (quality: {quality})")
        
        # A folder of its own, so two jobs with the same video never touch each other's files
        folder = Path(tempfile.mkdtemp(prefix="yt_", dir=self.temp_dir))
        try:
            # Both downloads below read this instead of asking YouTube about the video again
            info_file = folder / "info.json"
            info_file.write_text(json.dumps(info), encoding="utf-8")
            
            return DownloadResult(
                video_path=self._download_video(video_id, info_file, folder, quality, stop_event),
                subtitle_path=self._download_subtitles(info, info_file, folder, stop_event),
                video_id=video_id,
                title=info.get("title") or "",
                duration=info.get("duration") or 0,
                description=info.get("description") or "",
                thumbnail_url=info.get("thumbnail"),
                folder=folder
            )
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
    
    def _check_downloadability(self, metadata: dict):
        """Check if video can be downloaded."""
        # Check if live
        if metadata.get("is_live"):
            raise DownloadError("Cannot download live streams")
        
        # Check duration (max 2 hours for processing)
        duration = metadata.get("duration") or 0
        if duration > 7200:
            logger.warning(f"Video is {duration/60:.1f} minutes long. Processing may take a while.")
        
        # Check availability
        availability = metadata.get("availability")
        if availability in ["private", "premium_only"]:
            raise DownloadError(f"Video is {availability}")
        
        # Check age-gating
        if (metadata.get("age_limit") or 0) > 0:
            logger.warning("Video is age-restricted. May require authentication.")
    
    def _format_options(self, quality: str) -> List[str]:
        """What to ask yt-dlp for. Sizes mean the short side, so they work for upright videos too."""
        usual = "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/bestvideo+bestaudio/best"
        if not quality or quality == "best":
            # More detail than the clip can show only costs time
            return ["-f", usual, "-S", f"res:{self.width}"]
        if quality in RESOLUTIONS:
            return ["-f", usual, "-S", f"res:{quality}"]
        # It is a specific Format ID (e.g. "137")
        return ["-f", f"{quality}+bestaudio[ext=m4a]/{quality}+bestaudio/{quality}/{usual}"]
    
    def _download_video(self, video_id: str, info_file: Path, folder: Path, quality: str, stop_event=None) -> Path:
        """Download video file with specified quality."""
        output_path = folder / "video.mp4"
        cmd = [
            *ytdlp_command(),
            *self._format_options(quality),
            "--merge-output-format", "mp4",
            "-o", str(folder / "video.%(ext)s"),
            "--no-playlist",
            "--socket-timeout", "30",
        ]
        source = ["--load-info-json", str(info_file)]
        
        for attempts_left in (2, 1, 0):
            try:
                result = run([*cmd, *source], timeout=3600, stop_event=stop_event)
            except subprocess.TimeoutExpired:
                raise DownloadError("The download took more than an hour, so it was stopped. Try a lower quality.")
            if result.returncode == 0:
                break
            if not attempts_left or not re.search(PASSING, result.stderr, re.IGNORECASE):
                raise DownloadError(explain(result.stderr))
            # YouTube now and then refuses a link it has just given out. A new link then works
            logger.warning("YouTube did not send the video, trying again")
            time.sleep(RETRY_PAUSE)
            source = [link(video_id)]
        
        if not output_path.exists():
            # A video that comes in one piece keeps its own kind of file
            others = [f for f in folder.glob("video.*") if f.suffix in (".webm", ".mkv", ".mov", ".3gp", ".flv")]
            if not others:
                raise DownloadError("The download finished, but there is no video file")
            output_path = others[0]
        
        logger.info(f"Video downloaded: {output_path.stat().st_size / 1e6:.0f} MB")
        return output_path
    
    def _download_subtitles(self, info: dict, info_file: Path, folder: Path, stop_event=None) -> Optional[Path]:
        """Download the captions in the language of the video, if there are any."""
        language = pick_captions(info)
        if not language:
            logger.info("No captions in the language of this video, will use Whisper")
            return None
        
        cmd = [
            *ytdlp_command(),
            "--write-auto-sub",
            "--write-sub",
            "--sub-lang", language,
            "--sub-format", "vtt",
            "--skip-download",
            "-o", str(folder / "captions"),
            "--socket-timeout", "30",
            "--load-info-json", str(info_file),
        ]
        
        try:
            result = run(cmd, timeout=120, stop_event=stop_event)
        except subprocess.TimeoutExpired:
            logger.warning("The captions took too long to download, will use Whisper")
            return None
        
        found = next(folder.glob("captions*.vtt"), None)
        if found:
            logger.info(f"Captions found: {language}")
        else:
            logger.warning(f"The captions could not be downloaded, will use Whisper. {explain(result.stderr) if result.returncode else ''}")
        return found
