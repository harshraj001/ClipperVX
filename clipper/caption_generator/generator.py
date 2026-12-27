"""Caption generation with LLM enhancement."""

import json
import re
import unicodedata
from datetime import datetime
from dataclasses import dataclass
from typing import List

from ..transcriber import Transcript, Segment, Word
from ..clip_selector import ClipCandidate
from ..config import Config
from ..utils import get_logger

logger = get_logger(__name__)


def _extract_json_object(text: str) -> str:
    """Extract the outermost balanced JSON object from text."""
    start_idx = text.find('{')
    if start_idx == -1:
        return text
    
    brace_count = 0
    in_string = False
    escape_next = False
    
    for i, char in enumerate(text[start_idx:], start=start_idx):
        if escape_next:
            escape_next = False
            continue
        if char == '\\':
            escape_next = True
            continue
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == '{':
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0:
                return text[start_idx:i+1]
    
    return text[start_idx:]


def _repair_json(json_str: str) -> str:
    """Attempt to repair truncated JSON by closing open brackets/braces."""
    json_str = _extract_json_object(json_str)
    
    open_braces = json_str.count('{') - json_str.count('}')
    open_brackets = json_str.count('[') - json_str.count(']')
    
    if open_braces > 0 or open_brackets > 0:
        last_complete = json_str.rfind('}')
        if last_complete > 0:
            after_last = json_str[last_complete+1:].strip()
            if after_last.startswith(','):
                json_str = json_str[:last_complete+1]
                open_braces = json_str.count('{') - json_str.count('}')
                open_brackets = json_str.count('[') - json_str.count(']')
    
    json_str = json_str.rstrip()
    if json_str.endswith(','):
        json_str = json_str[:-1]
    
    json_str += ']' * max(0, open_brackets)
    json_str += '}' * max(0, open_braces)
    
    return json_str


@dataclass
class Caption:
    """A single caption entry."""
    start: float  # Relative to clip start
    end: float    # Relative to clip start
    text: str
    emphasis_words: List[str] = None
    words: List[Word] = None  # when each word is said, relative to clip start
    
    def __post_init__(self):
        if self.emphasis_words is None:
            self.emphasis_words = []
        if self.words is None:
            self.words = []


CAPTION_PROMPT = '''Pick the words that a viewer should notice in the captions of this short video.

TRANSCRIPT:
{segment_text}

RULES:
1. Use only words from the transcript, spelled the same way
2. Pick about one word in ten: numbers, surprising words and the point of each sentence
3. Never pick filler words such as "the", "and" or "really"

Return ONLY this JSON, no other text:
{{"emphasis_words": ["secret", "nobody"]}}'''

MAX_WORDS = 4
MAX_LETTERS = 24
AI_TIMEOUT = 60  # seconds to wait for an answer
PAUSE = 0.6  # seconds of silence that end a caption

EMPHASIS_WORDS = {
    "secret", "amazing", "incredible", "never", "always", "best", "worst", "only", "must", "need", "stop",
    "wait", "look", "watch", "listen", "important", "truth", "real", "actually", "literally", "seriously",
    "game", "changer", "changed", "everything", "nothing",
}


def plain(word: str) -> str:
    """A word without punctuation or capitals, for comparing."""
    return re.sub(r"[^\w']", "", word).lower()


def is_wide(letter: str) -> bool:
    """Chinese, Japanese and Korean letters take the room of two others."""
    return unicodedata.east_asian_width(letter) in "WF"


def width(text: str) -> int:
    return sum(2 if is_wide(letter) else 1 for letter in text)


def unspaced(word: str) -> bool:
    """Chinese and Japanese are written without spaces. Korean has spaces."""
    return any(is_wide(letter) and not "\uac00" <= letter <= "\ud7a3" for letter in word)


def join(words: List[str]) -> str:
    """Words as they are written: with spaces, except between Chinese or Japanese ones."""
    text = ""
    for before, word in zip([""] + words, words):
        text += word if not before or (unspaced(before) and unspaced(word)) else f" {word}"
    return text


def pieces(word: Word) -> List[Word]:
    """A whole line of Chinese or Japanese arrives as one word. Cut it, so it fits and lights up bit by bit."""
    size = 4
    if not unspaced(word.word) or len(word.word) <= size:
        return [word]
    parts = [word.word[i:i + size] for i in range(0, len(word.word), size)]
    if len(parts[-1]) == 1:
        parts[-2:] = [parts[-2] + parts[-1]]
    each = (word.end - word.start) / len(word.word)
    cut, start = [], word.start
    for part in parts:
        cut.append(Word(part, start, start + each * len(part)))
        start += each * len(part)
    return cut


class CaptionGenerator:
    """Generates captions for video clips."""
    
    def __init__(self, config: Config, use_llm: bool = True):
        self.config = config
        self.use_llm = use_llm
        self._client = None
    
    def generate(
        self,
        transcript: Transcript,
        clip: ClipCandidate
    ) -> List[Caption]:
        """
        Generate captions for a clip.
        
        Args:
            transcript: Full video transcript
            clip: Clip candidate with start/end times
            
        Returns:
            List of Caption objects with times relative to clip start
        """
        # Get segments within clip range
        segments = transcript.get_segments_in_range(clip.start, clip.end)
        
        if not segments:
            logger.warning(f"No segments found for clip {clip.start}-{clip.end}")
            return []
        
        emphasis = EMPHASIS_WORDS
        if self.use_llm:
            try:
                emphasis = self._pick_emphasis(segments) or EMPHASIS_WORDS
            except Exception as e:
                logger.warning(f"Could not ask the AI which words to stress: {e}, using the built-in list")

        return self._time_captions(self._words_in_clip(segments, clip), clip.end - clip.start, emphasis)

    def _words_in_clip(self, segments: List[Segment], clip: ClipCandidate) -> List[Word]:
        """Every word said during the clip, with times relative to its start."""
        words = []
        for segment in segments:
            timed = segment.words
            if not timed:
                parts = segment.text.split()
                each = (segment.end - segment.start) / max(1, len(parts))
                timed = [Word(p, segment.start + i * each, segment.start + (i + 1) * each) for i, p in enumerate(parts)]
            for word in (piece for whole in timed for piece in pieces(whole)):
                if word.word.strip() and clip.start <= (word.start + word.end) / 2 < clip.end:
                    words.append(Word(word.word.strip(), max(0.0, word.start - clip.start), word.end - clip.start))
        return words

    def _time_captions(self, words: List[Word], length: float, emphasis: set) -> List[Caption]:
        """Short captions that appear exactly when their words are said."""
        groups = []
        for word in words:
            group = groups[-1] if groups else None
            if (
                group is None
                or (len(group) >= MAX_WORDS and not unspaced(word.word))
                or width(join([w.word for w in group] + [word.word])) > MAX_LETTERS
                or word.start - group[-1].end > PAUSE
                or group[-1].word[-1] in ".!?。！？"
            ):
                groups.append([word])
            else:
                group.append(word)

        captions = []
        for i, group in enumerate(groups):
            following = groups[i + 1][0].start if i + 1 < len(groups) else length
            # Stay up through a short breath, so the captions do not flicker
            end = following if following - group[-1].end <= PAUSE else group[-1].end + 0.2
            shown = [Word(w.word.upper() if plain(w.word) in emphasis else w.word, w.start, w.end) for w in group]
            captions.append(Caption(
                start=group[0].start,
                end=max(group[0].start + 0.1, min(end, length)),
                text=join([w.word for w in shown]),
                emphasis_words=[w.word for w in shown if plain(w.word) in emphasis],
                words=shown
            ))
        return captions

    def _pick_emphasis(self, segments: List[Segment]) -> set:
        """Ask the AI which words to stress. It never changes the words or their times."""
        text = " ".join(segment.text for segment in segments)
        return self._parse_response(self._call_llm(CAPTION_PROMPT.format(segment_text=text)))
    
    def _call_llm(self, prompt: str) -> str:
        """Call LLM."""
        from rich.console import Console
        from rich.panel import Panel
        from rich.syntax import Syntax
        
        console = Console()
        
        if self._client is None:
            if self.config.llm_provider == "antigravity":
                from ..llm.antigravity_client import AntigravityClient
                client = AntigravityClient()
                if not client.is_authenticated():
                    raise RuntimeError("not signed in to Antigravity")
                self._client = client
            elif self.config.llm_provider == "gemini":
                from google import genai
                self._client = genai.Client(
                    api_key=self.config.get_api_key(),
                    http_options=genai.types.HttpOptions(timeout=AI_TIMEOUT * 1000)
                )
            else:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.config.get_api_key(), timeout=AI_TIMEOUT)
        
        # Log the request
        console.print()
        console.print(Panel(
            f"[bold magenta]Model:[/] {self.config.llm_model}\n"
            f"[bold magenta]Provider:[/] {self.config.llm_provider}",
            title="LLM Request - Caption Generation",
            border_style="magenta"
        ))
        console.print(Panel(prompt[:400] + "..." if len(prompt) > 400 else prompt, 
                           title="Prompt (truncated)", border_style="dim"))
        
        if self.config.llm_provider == "antigravity":
            result = self._client.generate(
                prompt=prompt,
                model=self.config.llm_model,
                temperature=0.5,
                max_tokens=8192
            )
        elif self.config.llm_provider == "gemini":
            from google import genai
            response = self._client.models.generate_content(
                model=self.config.llm_model,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    max_output_tokens=8192,
                    response_mime_type="application/json"
                )
            )
            result = response.text
        else:
            response = self._client.chat.completions.create(
                model=self.config.openai_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,
                max_tokens=4096
            )
            result = response.choices[0].message.content
        
        # Log the response to console
        response_len = len(result)
        console.print(Panel(
            Syntax(result[:800] + "..." if response_len > 800 else result, 
                   "json", theme="monokai", word_wrap=True),
            title=f"LLM Response ({response_len} chars)",
            border_style="green"
        ))
        console.print()
        
        # Log COMPLETE response to file for debugging
        try:
            log_dir = self.config.output_dir / ".debug_logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / "llm_calibration.log"
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"\n{'='*80}\n")
                f.write(f"TIMESTAMP: {datetime.now()}\n")
                f.write(f"TYPE: CAPTION_GENERATION\n")
                f.write(f"MODEL: {self.config.llm_model}\n")
                f.write(f"RESPONSE_LENGTH: {response_len} chars\n")
                f.write(f"{'-'*40}\nPROMPT:\n{prompt}\n")
                f.write(f"{'-'*40}\nCOMPLETE RESPONSE:\n{result}\n")
                f.write(f"{'='*80}\n")
        except Exception:
            pass
            
        return result
    
    def _parse_response(self, response: str) -> set:
        """Read the list of words from the AI's answer. Models that think aloud put other text around it."""
        found = re.search(r'\{[^{}]*"emphasis_words"[\s\S]*', response or "")
        if not found:
            return set()
        try:
            data = json.loads(_repair_json(found.group(0)))
        except json.JSONDecodeError as e:
            logger.warning(f"The AI's list of words could not be read: {e}")
            return set()
        words = data.get("emphasis_words")
        return {plain(w) for w in words if isinstance(w, str) and plain(w)} if isinstance(words, list) else set()
