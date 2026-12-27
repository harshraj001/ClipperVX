"""Whisper transcription fallback."""

import re
import subprocess
from pathlib import Path
from typing import Callable, Optional

from ..utils import get_logger
from .vtt_parser import Transcript, Segment, Word

logger = get_logger(__name__)

SAMPLE_RATE = 16000


def read_audio(path: Path):
    """The sound of a video as numbers. FFmpeg is needed for the clips anyway, so nothing else has to read videos."""
    import numpy as np

    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-i", str(path), "-map", "0:a:0?", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
        timeout=1800,
    )
    if not result.stdout:
        reason = result.stderr.decode(errors="replace").strip()[-300:]
        raise RuntimeError(f"No sound could be read from this video. {reason}".strip())
    return np.frombuffer(result.stdout, dtype=np.float32)


class WhisperTranscriber:
    """Transcribe audio using Whisper when subtitles are unavailable."""
    
    # Remembered for as long as the program runs: trying a card without its libraries again hangs forever
    card_failed = False
    
    def __init__(self, model_size: str = "base", device: str = "auto"):
        """
        Initialize Whisper transcriber.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
            device: Device to use (auto, cpu, cuda)
        """
        self.model_size = model_size
        self.device = device
        self._model = None
    
    def _load_model(self):
        """Lazy load the Whisper model."""
        if self._model is None:
            if WhisperTranscriber.card_failed:
                self.device = "cpu"
            try:
                from faster_whisper import WhisperModel
                
                logger.info(f"Loading Whisper model: {self.model_size} (downloaded once, the first time it is used)")
                
                # Determine compute type based on device
                if self.device == "cuda":
                    compute_type = "float16"
                else:
                    compute_type = "int8"
                
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device if self.device != "auto" else "auto",
                    compute_type=compute_type
                )
                
                logger.info("Whisper model loaded")
                
            except ImportError:
                raise ImportError(
                    "faster-whisper not installed. Install with: pip install faster-whisper"
                )
            except Exception as e:
                # The model comes from the internet the first time
                if not re.search(r"connect|internet|resolve|timed? ?out|offline|LocalEntryNotFound|snapshot", f"{type(e).__name__} {e}", re.IGNORECASE):
                    raise
                raise RuntimeError(
                    f"The Whisper model '{self.model_size}' could not be downloaded. "
                    "Check the internet connection and try again. It is only needed the first time."
                ) from e
    
    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        on_progress: Optional[Callable[[float], None]] = None
    ) -> Transcript:
        """
        Transcribe audio file.
        
        Args:
            audio_path: Path to audio/video file
            language: Language code (en, es, etc.), or None to detect it
            on_progress: Called with how much is done, from 0 to 1. An error raised there stops the work
            
        Returns:
            Transcript object with word-level timestamps
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        self._load_model()
        
        logger.info(f"Transcribing: {audio_path}")
        
        audio = read_audio(audio_path)
        try:
            found, info = self._listen(audio, language, on_progress)
        except RuntimeError as e:
            # A graphics card without its CUDA libraries looks usable until the work starts
            if self.device == "cpu" or not re.search(r"cuda|cublas|cudnn|\bgpu\b|out of memory", str(e), re.IGNORECASE):
                raise
            logger.warning(f"The graphics card could not be used ({e}), using the processor instead")
            WhisperTranscriber.card_failed = True
            self.device, self._model = "cpu", None
            self._load_model()
            found, info = self._listen(audio, language, on_progress)
        
        logger.info(f"Detected language: {info.language} (probability: {info.language_probability:.2f})")
        
        segments = []
        max_end = 0.0
        
        for segment in found:
            words = []
            
            if segment.words:
                for word_info in segment.words:
                    words.append(Word(
                        word=word_info.word.strip(),
                        start=word_info.start,
                        end=word_info.end
                    ))
            
            segments.append(Segment(
                start=segment.start,
                end=segment.end,
                text=segment.text.strip(),
                words=words
            ))
            
            max_end = max(max_end, segment.end)
        
        logger.info(f"Transcribed {len(segments)} segments")
        
        return Transcript(
            segments=segments,
            duration=max_end
        )

    def _listen(self, audio, language: Optional[str], on_progress=None):
        """Run the model to the end. It works piece by piece, so problems only show up along the way."""
        segments, info = self._model.transcribe(
            audio,
            language=language,
            word_timestamps=True,
            vad_filter=True,  # Filter out non-speech
            vad_parameters=dict(min_silence_duration_ms=500)
        )
        found = []
        for segment in segments:
            found.append(segment)
            if on_progress:
                on_progress(min(1.0, segment.end / max(1.0, len(audio) / SAMPLE_RATE)))
        return found, info
