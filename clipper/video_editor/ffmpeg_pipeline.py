"""FFmpeg video processing pipeline."""

import subprocess
import shutil
import tempfile
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional

from ..caption_generator import Caption
from ..clip_selector import ClipCandidate
from ..config import Config
from .ass_generator import ASSGenerator
from ..utils import get_logger
from ..utils.process import run

logger = get_logger(__name__)


@dataclass
class RenderResult:
    """Result of video rendering."""
    output_path: Path
    duration: float
    success: bool
    error: Optional[str] = None


class FFmpegPipeline:
    """FFmpeg-based video processing pipeline."""
    
    def __init__(self, config: Config):
        self.config = config
        self.temp_dir = config.temp_dir
        self.ass_generator = ASSGenerator(
            width=config.target_width,
            height=config.target_height,
            style=config.caption_style
        )
        
        # Verify FFmpeg is available
        if not self._check_ffmpeg():
            raise RuntimeError("FFmpeg not found. Please install FFmpeg.")
    
    def _check_ffmpeg(self) -> bool:
        """Check if FFmpeg is available."""
        try:
            result = subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                timeout=10
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False
    
    def render(
        self,
        video_path: Path,
        clip: ClipCandidate,
        captions: List[Caption],
        output_path: Path,
        stop_event=None
    ) -> RenderResult:
        """
        Render a clip with burned-in captions.
        
        Pipeline:
        1. Extract clip segment
        2. Convert to 9:16 with blur background
        3. Burn subtitles
        
        Args:
            video_path: Source video path
            clip: Clip with start/end times
            captions: List of captions (times relative to clip start)
            output_path: Output video path
            stop_event: Optional threading.Event that ends the work (InterruptedError)
            
        Returns:
            RenderResult with output path and status
        """
        video_path = Path(video_path).resolve()
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Rendering clip: {clip.start:.1f}s - {clip.end:.1f}s")
        
        # A folder of its own: two jobs at once must not use each other's captions
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix="render_", dir=self.temp_dir)).resolve()
        try:
            self.ass_generator.generate(captions, work_dir / "captions.ass")
            self._stage_fonts(self.config.fonts_dir, work_dir / "fonts")
            
            self._run_ffmpeg_render(
                video_path, clip.start, clip.end, work_dir, stop_event,
                title=getattr(clip, 'title', '') or '',
                description=getattr(clip, 'description', '') or ''
            )
            # Only a finished clip gets its real name, so a stopped one never looks like a good one
            shutil.move(work_dir / "clip.mp4", output_path)
            
            logger.info(f"Rendered: {output_path}")
            
            return RenderResult(
                output_path=output_path,
                duration=clip.end - clip.start,
                success=True
            )
            
        except InterruptedError:
            raise
        except Exception as e:
            logger.error(f"Render failed: {e}")
            return RenderResult(
                output_path=output_path,
                duration=0,
                success=False,
                error=str(e)
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
    
    def _filter(self) -> str:
        """The FFmpeg steps from any video to an upright one with captions."""
        w = self.config.target_width
        h = self.config.target_height
        # Blurring a small copy and enlarging it looks the same and is many times faster
        small_w, small_h = max(16, w // 8 * 2), max(16, h // 8 * 2)
        
        return (
            # Some videos have pixels that are not square
            f"[0:v]scale=trunc(iw*sar/2)*2:trunc(ih/2)*2,setsar=1,split=2[back][front];"
            # Create blurred background
            f"[back]scale={small_w}:{small_h}:force_original_aspect_ratio=increase,"
            f"crop={small_w}:{small_h},boxblur=5:5,scale={w}:{h},setsar=1[bg];"
            # Scale foreground to fit, in width and in height
            f"[front]scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2[fg];"
            # Overlay foreground centered on background
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,"
            # Burn subtitles. FFmpeg runs inside the work folder, because a full path with
            # a quote, a colon or a bracket in it would be read as part of this command
            f"ass=captions.ass:fontsdir=fonts[outv]"
        )
    
    def _run_ffmpeg_render(
        self,
        input_path: Path,
        start: float,
        end: float,
        work_dir: Path,
        stop_event=None,
        title: str = "",
        description: str = ""
    ):
        """Run FFmpeg to render clip.mp4 in the work folder."""
        duration = end - start
        
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",  # Overwrite output
            "-ss", f"{start:.3f}",  # Seek before input (faster)
            "-t", f"{duration:.3f}", # Use duration instead of -to for safer cutting
            "-i", str(input_path),
            "-filter_complex", self._filter(),
            "-map", "[outv]",
            "-map", "0:a:0?",  # The first sound track, if there is one
            
            # Metadata handling
            "-map_metadata", "-1",  # Strip all source metadata
            "-metadata", f"title={title[:200]}",
            "-metadata", f"comment={description[:1000]}",
            
            "-c:v", "libx264",
            "-preset", self.config.ffmpeg_preset,
            # Force shorter keyframe interval (GOP) for better seeking in stripped clips
            "-g", "60", 
            "-crf", str(self.config.ffmpeg_crf),
            "-c:a", "aac",
            "-ac", "2",
            "-b:a", self.config.audio_bitrate,
            "-movflags", "+faststart",  # Enable fast start for web
            "-pix_fmt", "yuv420p",  # Compatibility
            "clip.mp4"
        ]
        
        logger.debug(f"FFmpeg command: {' '.join(cmd)}")
        
        # A long clip on a slow computer needs more than ten minutes
        limit = max(600, duration * 60)
        try:
            result = run(cmd, timeout=limit, stop_event=stop_event, cwd=work_dir)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"FFmpeg needed more than {limit / 60:.0f} minutes for this clip, so it was stopped")
        
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg failed: {result.stderr.strip()[-500:]}")
    
    def extract_clip_only(
        self,
        video_path: Path,
        start: float,
        end: float,
        output_path: Path
    ) -> Path:
        """Extract clip without processing (for debugging)."""
        cmd = [
            "ffmpeg",
            "-y",
            "-ss", str(start),
            "-t", str(end - start),
            "-i", str(video_path),
            "-c", "copy",
            str(output_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode != 0:
            raise RuntimeError(f"Clip extraction failed: {result.stderr}")
        
        return output_path
    
    def get_video_info(self, video_path: Path) -> dict:
        """Get video information using ffprobe."""
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(video_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {result.stderr}")
        
        import json
        return json.loads(result.stdout)
    
    def _stage_fonts(self, source_dir: Path, dest_dir: Path):
        """Stage fonts from source to destination (flat structure)."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all font files recursively
        font_extensions = {".ttf", ".otf", ".TTF", ".OTF"}
        
        for file_path in source_dir.rglob("*"):
            if file_path.suffix in font_extensions and file_path.is_file():
                # Copy with original name to flat directory
                try:
                    shutil.copy2(file_path, dest_dir / file_path.name)
                except Exception as e:
                    logger.warning(f"Failed to copy font {file_path}: {e}")
