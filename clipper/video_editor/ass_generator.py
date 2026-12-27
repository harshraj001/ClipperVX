"""ASS subtitle file generator."""

import unicodedata
from pathlib import Path
from typing import List
from dataclasses import dataclass

from ..caption_generator import Caption
from ..caption_generator.generator import join, unspaced
from ..config import CaptionStyle

HIGHLIGHT = "&H0000FFFF"  # Yellow (AABBGGRR format)


@dataclass
class ASSStyle:
    """ASS subtitle style configuration."""
    name: str = "Default"
    fontname: str = "Komika Axis"
    fontsize: int = 72
    primary_color: str = "&H00FFFFFF"  # White (AABBGGRR format)
    secondary_color: str = "&H000000FF"  # Red
    outline_color: str = "&H00000000"  # Black
    back_color: str = "&H80000000"  # Semi-transparent black
    bold: int = 1
    italic: int = 0
    underline: int = 0
    strikeout: int = 0
    scale_x: int = 100
    scale_y: int = 100
    spacing: int = 0
    angle: int = 0
    border_style: int = 1  # 1 = outline + shadow
    outline: int = 4
    shadow: int = 2
    alignment: int = 2  # 2 = bottom center
    margin_l: int = 50
    margin_r: int = 50
    margin_v: int = 400
    encoding: int = 1


class ASSGenerator:
    """Generates ASS subtitle files for FFmpeg burning."""
    
    def __init__(
        self,
        width: int = 1080,
        height: int = 1920,
        style: CaptionStyle = None
    ):
        self.width = width
        self.height = height
        
        # Build ASS style from config
        self.style = ASSStyle()
        self.highlight = style.highlight if style else True
        if style:
            self.style.fontname = style.font.replace("-", " ")
            self.style.fontsize = style.fontsize
            self.style.primary_color = style.color
            self.style.outline_color = style.outline_color
            self.style.outline = style.outline_width
            self.style.shadow = style.shadow_depth
            self.style.margin_v = style.margin_v
    
    def generate(self, captions: List[Caption], output_path: Path) -> Path:
        """
        Generate ASS file from captions.
        
        Args:
            captions: List of Caption objects
            output_path: Path to save ASS file
            
        Returns:
            Path to generated ASS file
        """
        output_path = Path(output_path)
        
        content = self._build_header()
        content += self._build_styles()
        content += self._build_events(captions)
        
        output_path.write_text(content, encoding='utf-8-sig')  # BOM for compatibility
        
        return output_path
    
    def _build_header(self) -> str:
        """Build ASS script info header."""
        return f"""[Script Info]
Title: ClipperVX Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {self.width}
PlayResY: {self.height}

"""
    
    def _build_styles(self) -> str:
        """Build ASS styles section."""
        s = self.style
        
        style_line = (
            f"Style: {s.name},{s.fontname},{s.fontsize},"
            f"{s.primary_color},{s.secondary_color},{s.outline_color},{s.back_color},"
            f"{s.bold},{s.italic},{s.underline},{s.strikeout},"
            f"{s.scale_x},{s.scale_y},{s.spacing},{s.angle},"
            f"{s.border_style},{s.outline},{s.shadow},{s.alignment},"
            f"{s.margin_l},{s.margin_r},{s.margin_v},{s.encoding}"
        )
        
        return f"""[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{style_line}

"""
    
    def _build_events(self, captions: List[Caption]) -> str:
        """Build ASS events/dialogue section."""
        lines = ["[Events]"]
        lines.append("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text")
        
        for caption in captions:
            for start, end, text in self._moments(caption):
                start_time, end_time = self._seconds_to_ass_time(start), self._seconds_to_ass_time(end)
                if start_time != end_time:
                    lines.append(f"Dialogue: 0,{start_time},{end_time},Default,,0,0,0,,{text}")
        
        return "\n".join(lines) + "\n"

    def _moments(self, caption: Caption):
        """One line for each moment of a caption. With highlighting, each word lights up while it is said."""
        if not self.highlight or not caption.words:
            stressed = set(caption.emphasis_words)
            yield caption.start, caption.end, " ".join(self._word(w, w in stressed) for w in caption.text.split())
            return
        for i, word in enumerate(caption.words):
            start = caption.start if i == 0 else word.start
            end = caption.words[i + 1].start if i + 1 < len(caption.words) else caption.end
            parts = [
                self._word(join([w.word for w in caption.words[:i]]), False),
                self._word(word.word, True),
                self._word(join([w.word for w in caption.words[i + 1:]]), False),
            ]
            if any(unicodedata.bidirectional(letter) in ("R", "AL") for letter in caption.text):
                # Arabic and Hebrew run from right to left, but each colour is placed from left to right
                parts.reverse()
            space = "" if all(unspaced(w.word) for w in caption.words) else " "
            yield start, end, space.join(part for part in parts if part)

    def _word(self, word: str, lit: bool) -> str:
        # Braces and backslashes are commands in this format, and captions come from other people's videos
        safe = word.replace("\\", "/").replace("{", "(").replace("}", ")")
        return f"{{\\c{HIGHLIGHT}&}}{safe}{{\\r}}" if lit else safe
    
    def _seconds_to_ass_time(self, seconds: float) -> str:
        """Convert seconds to ASS timestamp format (H:MM:SS.CC)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        whole_secs = int(secs)
        centiseconds = int((secs % 1) * 100)
        
        return f"{hours}:{minutes:02d}:{whole_secs:02d}.{centiseconds:02d}"
