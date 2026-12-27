"""Main orchestrator for the ClipperVX pipeline."""

import json
import re
import shutil
import time
from pathlib import Path
from typing import List, Optional, Callable
from dataclasses import dataclass, field

from .config import Config
from .downloader import YouTubeDownloader, DownloadResult
from .transcriber import VTTParser, WhisperTranscriber, Transcript
from .clip_selector import HeuristicSelector, LLMClipSelector, ClipCandidate
from .caption_generator import CaptionGenerator
from .video_editor import FFmpegPipeline, RenderResult
from .utils import get_logger, setup_logging

logger = get_logger(__name__)


@dataclass
class ClipResult:
    """Result for a single processed clip."""
    output_path: Path
    start: float
    end: float
    duration: float
    hook: str
    virality_score: float
    title: str = ""
    description: str = ""
    hashtags: List[str] = field(default_factory=list)


@dataclass
class ProcessResult:
    """Result of processing a YouTube URL."""
    source_url: str
    source_title: str
    video_id: str
    folder: Optional[Path] = None  # where the clips are
    clips: List[ClipResult] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "source_url": self.source_url,
            "source_title": self.source_title,
            "video_id": self.video_id,
            "clips": [
                {
                    "filename": c.output_path.name,
                    "start": c.start,
                    "end": c.end,
                    "duration": c.duration,
                    "hook": c.hook,
                    "virality_score": c.virality_score,
                    "title": c.title,
                    "description": c.description,
                    "hashtags": c.hashtags,
                    "relative_path": f"{c.output_path.parent.name}/{c.output_path.name}"
                }
                for c in self.clips
            ],
            "errors": self.errors
        }


def new_folder(parent: Path, name: str) -> Path:
    """A new folder. Making clips of a video again must not replace the clips made before."""
    parent.mkdir(parents=True, exist_ok=True)
    for number in range(1, 10000):
        folder = parent / (name if number == 1 else f"{name}_{number}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise RuntimeError(f"Too many folders named {name} in {parent}")


def remove_old_leftovers(temp_dir: Path, hours: float = 24):
    """Uploads, and files of runs that were cut off (power cut, closed window), would otherwise stay forever."""
    for prefix in ("local_", "yt_", "render_"):
        for folder in temp_dir.glob(f"{prefix}*"):
            try:
                if folder.is_dir() and time.time() - folder.stat().st_mtime > hours * 3600:
                    shutil.rmtree(folder, ignore_errors=True)
                    logger.info(f"Removed old temporary files: {folder.name}")
            except OSError:
                continue


class ClipperOrchestrator:
    """Main orchestrator for the video processing pipeline."""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config.load_default()
        
        remove_old_leftovers(self.config.temp_dir)
        
        # Initialize components
        self.downloader = YouTubeDownloader(self.config.temp_dir, min(self.config.target_width, self.config.target_height))
        self.vtt_parser = VTTParser()
        self.whisper = WhisperTranscriber(model_size=self.config.whisper_model)
        self.heuristic_selector = HeuristicSelector(
            min_length=self.config.min_clip_length,
            max_length=self.config.max_clip_length
        )
        self.llm_selector = LLMClipSelector(self.config)
        self.caption_generator = CaptionGenerator(self.config)
        self.video_editor = FFmpegPipeline(self.config)
    
    def run(
        self,
        url: str,
        max_clips: int = 3,
        min_length: int = None,
        max_length: int = None,
        quality: str = "best",
        use_llm: bool = True,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        stop_event: Optional[any] = None
    ) -> ProcessResult:
        """
        Process a YouTube URL and generate clips.
        
        Args:
            url: YouTube video URL
            max_clips: Maximum number of clips to generate
            min_length: Minimum clip length (seconds)
            max_length: Maximum clip length (seconds)
            quality: Video quality (format ID or 'best')
            use_llm: Whether to use LLM for clip selection
            progress_callback: Optional callback(stage, progress)
            stop_event: Optional threading.Event to check for cancellation
            
        Returns:
            ProcessResult with generated clips
        """
        self.caption_generator.use_llm = use_llm
        min_length = min_length or self.config.min_clip_length
        max_length = max_length or self.config.max_clip_length
        
        result = ProcessResult(
            source_url=url,
            source_title="",
            video_id=""
        )
        
        def update_progress(stage: str, percent: int):
            """Update progress with direct percentage."""
            if stop_event and stop_event.is_set():
                raise InterruptedError("Job cancelled by user")
                
            if progress_callback:
                progress_callback(stage, percent / 100.0)
            logger.info(f"[{percent}%] {stage}")
        
        download = None
        try:
            # Step 1: Download video (0-15%)
            update_progress("Downloading video...", 5)
            download = self.downloader.download(url, quality=quality, stop_event=stop_event)
            result.source_title = download.title
            result.video_id = download.video_id
            update_progress("Download complete", 15)
            
            # Step 2: Transcribe (15-35%)
            update_progress("Transcribing audio...", 20)
            transcript = self._get_transcript(
                download, lambda part: update_progress("Transcribing audio...", 20 + int(15 * part))
            )
            update_progress("Transcription complete", 35)
            
            self._make_clips(
                result, download.video_path, transcript, max_clips, min_length, max_length,
                use_llm, update_progress, stop_event
            )
            
        except InterruptedError as e:
            logger.info(f"Cancellation caught in orchestrator: {e}")
            raise e
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            result.errors.append(str(e))
        finally:
            if download:
                self._cleanup(download)
        
        return result
    
    def _make_clips(
        self,
        result: ProcessResult,
        video_path: Path,
        transcript: Transcript,
        max_clips: int,
        min_length: int,
        max_length: int,
        use_llm: bool,
        update_progress: Callable[[str, int], None],
        stop_event=None
    ):
        """Choose the clips and render them (35-100%). Adds them, and anything that went wrong, to the result."""
        if not transcript.segments:
            raise RuntimeError("Nobody seems to speak in this video, so there is nothing to choose clips from")
        
        # Step 3: Select clips (35-45%)
        update_progress("Analyzing for best clips...", 38)
        clips = self._select_clips(
            transcript, result.source_title, max_clips,
            min_length, max_length, use_llm, result.errors
        )
        update_progress("Clips selected", 45)
        
        if not clips:
            result.errors.append("No suitable clips found")
            return
        
        # Step 4: Process each clip (45-95%)
        result.folder = new_folder(self.config.output_dir, result.video_id)
        try:
            for i, clip in enumerate(clips):
                update_progress(f"Rendering clip {i+1}/{len(clips)}...", 45 + int(50 * i / len(clips)))
                
                try:
                    result.clips.append(self._process_clip(
                        video_path, transcript, clip, result.folder, i + 1, stop_event
                    ))
                except InterruptedError:
                    raise
                except Exception as e:
                    error_msg = f"Failed to process clip {i+1}: {e}"
                    logger.error(error_msg)
                    result.errors.append(error_msg)
                    continue
                update_progress(f"Clip {i+1}/{len(clips)} done", 45 + int(50 * (i + 1) / len(clips)))
            
            self._save_metadata(result, result.folder)
        finally:
            if not result.clips:
                shutil.rmtree(result.folder, ignore_errors=True)
        
        # Complete (100%)
        update_progress("Processing complete!", 100)
    
    def _get_transcript(self, download: DownloadResult, on_progress=None) -> Transcript:
        """Get transcript from subtitles or Whisper."""
        if download.subtitle_path and download.subtitle_path.exists():
            logger.info("Using YouTube captions")
            try:
                transcript = self.vtt_parser.parse(download.subtitle_path)
                if transcript.segments:
                    return transcript
                logger.warning("The YouTube captions are empty")
            except Exception as e:
                logger.warning(f"The YouTube captions could not be read: {e}")
        logger.info("Using Whisper transcription")
        return self.whisper.transcribe(download.video_path, on_progress=on_progress)
    
    def _select_clips(
        self,
        transcript: Transcript,
        title: str,
        max_clips: int,
        min_length: int,
        max_length: int,
        use_llm: bool,
        notes: Optional[List[str]] = None
    ) -> List[ClipCandidate]:
        """Select best clips from transcript."""
        clips = []
        if use_llm:
            try:
                clips = self.llm_selector.select(
                    transcript, title, max_clips, min_length, max_length
                )
            except Exception as e:
                logger.warning(f"LLM selection failed: {e}, using heuristics")
                # Asking again for the captions of every clip would only fail, or wait, again
                self.caption_generator.use_llm = False
                if notes is not None:
                    notes.append(f"The AI could not be used ({str(e)[:200]}), so the clips were chosen with the built-in rules")
        
        if not clips:
            # Fallback to heuristic selection
            self.heuristic_selector.min_length = min_length
            self.heuristic_selector.max_length = max_length
            clips = self.heuristic_selector.select(transcript, max_clips)
            
        # Log metadata check
        if clips:
            c = clips[0]
            logger.info(f"Clip metadata check - Title: '{c.title}', Desc: '{(c.description or "")[:20]}...', Tags: {c.hashtags}")
            
        return clips
    
    def _process_clip(
        self,
        video_path: Path,
        transcript: Transcript,
        clip: ClipCandidate,
        output_dir: Path,
        clip_number: int,
        stop_event=None
    ) -> ClipResult:
        """Process a single clip."""
        # Generate captions
        captions = self.caption_generator.generate(transcript, clip)
        
        # Render video
        output_path = output_dir / f"clip_{clip_number:03d}.mp4"
        render_result = self.video_editor.render(
            video_path, clip, captions, output_path, stop_event
        )
        
        if not render_result.success:
            raise RuntimeError(render_result.error)
        
        return ClipResult(
            output_path=render_result.output_path,
            start=clip.start,
            end=clip.end,
            duration=clip.end - clip.start,
            hook=clip.hook,
            virality_score=clip.virality_score,
            title=getattr(clip, 'title', ''),
            description=getattr(clip, 'description', ''),
            hashtags=getattr(clip, 'hashtags', None) or []
        )
    
    def _save_metadata(self, result: ProcessResult, output_dir: Path):
        """Save metadata JSON file."""
        metadata_path = output_dir / "metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)
        logger.info(f"Metadata saved: {metadata_path}")
    
    def _cleanup(self, download: DownloadResult):
        """Clean up temporary files."""
        if download.folder:
            shutil.rmtree(download.folder, ignore_errors=True)
    
    def clean_temp(self):
        """Clean all temporary files."""
        if self.config.temp_dir.exists():
            shutil.rmtree(self.config.temp_dir)
            self.config.temp_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Temp directory cleaned")
    
    def run_from_file(
        self,
        video_path: Path,
        max_clips: int = 3,
        min_length: int = None,
        max_length: int = None,
        use_llm: bool = True,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        stop_event: Optional[any] = None
    ) -> ProcessResult:
        """
        Process a local video file and generate clips.
        
        Args:
            video_path: Path to local video file
            max_clips: Maximum number of clips to generate
            min_length: Minimum clip length (seconds)
            max_length: Maximum clip length (seconds)
            use_llm: Whether to use LLM for clip selection
            progress_callback: Optional callback(stage, progress)
            stop_event: Optional threading.Event
            
        Returns:
            ProcessResult with generated clips
        """
        video_path = Path(video_path)
        self.caption_generator.use_llm = use_llm
        min_length = min_length or self.config.min_clip_length
        max_length = max_length or self.config.max_clip_length
        
        # Each upload has a folder of its own, so two videos with one name do not overwrite each other
        parent = video_path.parent.name
        video_id = parent if parent.startswith("local_") else re.sub(r"[^\w-]+", "_", video_path.stem)[:40] or "video"
        
        result = ProcessResult(
            source_url=str(video_path),
            source_title=video_path.name,
            video_id=video_id
        )
        
        def update_progress(stage: str, percent: int):
            if stop_event and stop_event.is_set():
                raise InterruptedError("Job cancelled by user")
            if progress_callback:
                progress_callback(stage, percent / 100.0)
            logger.info(f"[{percent}%] {stage}")
        
        try:
            # Transcribe using Whisper (no subtitles for local files)
            update_progress("Transcribing audio...", 5)
            transcript = self.whisper.transcribe(
                video_path, on_progress=lambda part: update_progress("Transcribing audio...", 5 + int(30 * part))
            )
            update_progress("Transcription complete", 35)
            
            self._make_clips(
                result, video_path, transcript, max_clips, min_length, max_length,
                use_llm, update_progress, stop_event
            )
            
        except InterruptedError as e:
            logger.info(f"Cancellation caught in run_from_file: {e}")
            raise e
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            result.errors.append(str(e))
        
        return result
