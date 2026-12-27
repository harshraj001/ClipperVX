"""From a caption file to a finished clip."""

import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from clipper.caption_generator import CaptionGenerator
from clipper.clip_selector import ClipCandidate, HeuristicSelector
from clipper.config import CaptionStyle, Config
from clipper.transcriber import Segment, Transcript, VTTParser, Word
from clipper.transcriber import whisper_fallback
from clipper.transcriber.whisper_fallback import SAMPLE_RATE, WhisperTranscriber, read_audio
from clipper.video_editor import FFmpegPipeline
from clipper.video_editor.ass_generator import ASSGenerator

# The shape of a real automatic caption file: lines roll up and are shown again
AUTOMATIC = """WEBVTT
Kind: captions
Language: en

00:00:00.160 --> 00:00:02.389 align:start position:0%
 
here's<00:00:00.500><c> the</c><00:00:01.000><c> secret</c>

00:00:02.389 --> 00:00:02.399 align:start position:0%
here's the secret
 

00:00:02.399 --> 00:00:04.000 align:start position:0%
here's the secret
nobody<00:00:03.000><c> tells</c><00:00:03.500><c> you</c>

00:00:04.000 --> 00:00:04.010 align:start position:0%
nobody tells you
 

00:00:04.010 --> 00:00:05.000 align:start position:0%
nobody tells you
listen

00:00:05.000 --> 00:00:05.010 align:start position:0%
listen
 
"""

HAND_WRITTEN = """WEBVTT

00:00:01.000 --> 00:00:02.000
<i>Yes &amp; no</i>

00:00:02.000 --> 00:00:03.000
Yes &amp; no
"""


def parse(tmp_path, text):
    file = tmp_path / "x.vtt"
    file.write_text(text, encoding="utf-8")
    return VTTParser().parse(file)


def clip(start, end):
    return ClipCandidate(start=start, end=end, hook="", virality_score=5, reason="")


def talk(seconds, line=5.0):
    """A talk with one sentence every `line` seconds."""
    segments = []
    for i in range(int(seconds / line)):
        start = i * line
        words = [Word(w, start + j * line / 5, start + (j + 1) * line / 5) for j, w in enumerate("this is sentence number one.".split())]
        segments.append(Segment(start, start + line, " ".join(w.word for w in words), words))
    return Transcript(segments, seconds)


def test_automatic_captions_are_not_repeated_and_keep_word_times(tmp_path):
    transcript = parse(tmp_path, AUTOMATIC)
    assert [s.text for s in transcript.segments] == ["here's the secret", "nobody tells you", "listen"]
    assert [(w.word, w.start) for w in transcript.segments[1].words] == [("nobody", 2.399), ("tells", 3.0), ("you", 3.5)]


def test_hand_written_captions_keep_repeated_lines(tmp_path):
    assert [s.text for s in parse(tmp_path, HAND_WRITTEN).segments] == ["Yes & no", "Yes & no"]


@pytest.mark.parametrize("shortest,longest", [(15, 60), (10, 20), (61, 90), (5, 12)])
def test_clips_have_the_length_asked_for(shortest, longest):
    clips = HeuristicSelector(shortest, longest).select(talk(300), 3)
    assert len(clips) == 3
    for one in clips:
        assert shortest <= one.end - one.start <= longest


def test_a_short_video_still_gives_a_clip():
    clips = HeuristicSelector(15, 60).select(talk(10), 3)
    assert [(c.start, c.end) for c in clips] == [(0, 10)]
    assert HeuristicSelector(15, 60).select(Transcript(), 3) == []


def test_without_ai_the_words_for_posting_are_what_is_said():
    first = HeuristicSelector(15, 60).select(talk(60), 1)[0]
    assert first.title == "This is sentence number one" and first.hashtags == []
    assert first.description.startswith("this is sentence number one. this is") and len(first.description) <= 200


def test_captions_follow_the_voice():
    generator = CaptionGenerator(Config(), use_llm=False)
    captions = generator.generate(talk(60), clip(10, 25))
    said = " ".join(c.text for c in captions)
    assert said.lower() == " ".join(["this is sentence number one."] * 3)
    assert captions[0].start == 0 and all(c.end <= 15 for c in captions)
    for one, following in zip(captions, captions[1:]):
        assert one.start < one.end <= following.start
    assert captions[1].words[0].word == "one." and captions[1].start == pytest.approx(4.0)


def test_without_ai_nothing_asks_the_ai(monkeypatch):
    generator = CaptionGenerator(Config(), use_llm=False)
    monkeypatch.setattr(generator, "_call_llm", lambda prompt: pytest.fail("the AI was asked"))
    assert generator.generate(talk(20), clip(0, 20))


@pytest.mark.parametrize("answer", ['{"emphasis_words": ["Number"]}', 'I think {this}.\n```json\n{"emphasis_words": ["number", 5, ""]}\n```', '{"emphasis_words": ["number"'])
def test_ai_only_chooses_which_words_to_stress(monkeypatch, answer):
    generator = CaptionGenerator(Config(), use_llm=True)
    monkeypatch.setattr(generator, "_call_llm", lambda prompt: answer)
    captions = generator.generate(talk(5), clip(0, 5))
    assert " ".join(c.text for c in captions) == "this is sentence NUMBER one."


@pytest.mark.parametrize("answer", ["", "sorry", '{"emphasis_words": 5}', "{{{"])
def test_a_bad_answer_never_loses_the_captions(monkeypatch, answer):
    generator = CaptionGenerator(Config(), use_llm=True)
    monkeypatch.setattr(generator, "_call_llm", lambda prompt: answer)
    assert " ".join(c.text for c in generator.generate(talk(5), clip(0, 5))) == "this is sentence number one."


def test_each_word_lights_up_and_captions_cannot_give_commands(tmp_path):
    words = Transcript([Segment(0, 2, "", [Word("{\\p1}hey", 0, 1), Word("you", 1, 2)])], 2)
    captions = CaptionGenerator(Config(), use_llm=False).generate(words, clip(0, 2))
    text = ASSGenerator().generate(captions, tmp_path / "a.ass").read_text(encoding="utf-8-sig")
    lines = [line for line in text.splitlines() if line.startswith("Dialogue")]
    assert lines == [
        "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,{\\c&H0000FFFF&}(/p1)hey{\\r} you",
        "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,(/p1)hey {\\c&H0000FFFF&}you{\\r}",
    ]
    steady = ASSGenerator(style=CaptionStyle(highlight=False)).generate(captions, tmp_path / "b.ass").read_text(encoding="utf-8-sig")
    assert steady.count("Dialogue") == 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_makes_a_real_clip(tmp_path):
    video = tmp_path / "it's a video.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=10:d=8", "-f", "lavfi", "-i", "sine=d=8", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(video)],
        check=True,
    )
    assert abs(len(read_audio(video)) / SAMPLE_RATE - 8) < 0.2

    config = Config(output_dir=tmp_path / "out", temp_dir=tmp_path / "temp", target_width=270, target_height=480, ffmpeg_preset="ultrafast")
    captions = CaptionGenerator(config, use_llm=False).generate(talk(8, 4), clip(2, 6))
    result = FFmpegPipeline(config).render(video, clip(2, 6), captions, tmp_path / "out" / "clip.mp4")
    assert result.success, result.error
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration", "-of", "json", str(result.output_path)],
        capture_output=True, text=True, check=True,
    )
    made = json.loads(probe.stdout)
    assert {s["codec_type"] for s in made["streams"]} == {"video", "audio"}
    assert (made["streams"][0]["width"], made["streams"][0]["height"]) == (270, 480)
    assert abs(float(made["format"]["duration"]) - 4) < 0.3


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_a_silent_video_says_so(tmp_path):
    video = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=5:d=1", str(video)], check=True)
    with pytest.raises(RuntimeError, match="No sound"):
        read_audio(video)


def test_a_graphics_card_without_its_libraries_falls_back_to_the_processor(tmp_path, monkeypatch):
    monkeypatch.setattr(whisper_fallback, "read_audio", lambda path: [0.0])
    used = []

    class Model:
        def __init__(self, device):
            self.device = device

        def transcribe(self, audio, **options):
            def pieces():
                if self.device != "cpu":
                    raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
                yield SimpleNamespace(start=0, end=1, text=" hello", words=[SimpleNamespace(word=" hello", start=0, end=1)])
            return pieces(), SimpleNamespace(language="en", language_probability=1.0)

    whisper = WhisperTranscriber()

    def load():
        if whisper._model is None:
            used.append(whisper.device)
            whisper._model = Model(whisper.device)

    monkeypatch.setattr(WhisperTranscriber, "card_failed", False)
    monkeypatch.setattr(whisper, "_load_model", load)
    assert [s.text for s in whisper.transcribe(tmp_path).segments] == ["hello"]
    assert used == ["auto", "cpu"]
    assert WhisperTranscriber.card_failed


def test_a_card_that_failed_is_not_tried_again(monkeypatch):
    # The next job makes a new transcriber, and trying the card a second time never ends
    used = []
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=lambda size, device, compute_type: used.append(device)))
    for failed in (False, True):
        monkeypatch.setattr(WhisperTranscriber, "card_failed", failed)
        WhisperTranscriber()._load_model()
    assert used == ["auto", "cpu"]


def test_a_clip_starts_at_the_beginning_of_a_sentence():
    lines = ["and that was the end", "of the first long story.", "Then we had the start", "of the other long story."]
    transcript = Transcript([Segment(i * 5, i * 5 + 5, text) for i, text in enumerate(lines)], 20)
    assert HeuristicSelector(10, 10).select(transcript, 1)[0].start == 10
