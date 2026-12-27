"""Downloads, folders, unusual videos and other things that go wrong in real use."""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from clipper import cli, orchestrator, web_server
from clipper.caption_generator import CaptionGenerator
from clipper.clip_selector import ClipCandidate, LLMClipSelector
from clipper.clip_selector.llm_selector import fit_length
from clipper.config import Config
from clipper.downloader import DownloadError, YouTubeDownloader, ytdlp_wrapper
from clipper.downloader.ytdlp_wrapper import explain, pick_captions
from clipper.orchestrator import ClipperOrchestrator, remove_old_leftovers
from clipper.transcriber import Segment, Transcript, VTTParser, Word
from clipper.uploader.youtube import YouTubeUploader, fitting_tags
from clipper.utils import extract_video_id, validate_youtube_url
from clipper.utils.process import run
from clipper.video_editor import FFmpegPipeline
from clipper.video_editor.ass_generator import ASSGenerator

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
ID = "MDMM9MZNcco"
INFO = {"title": "A talk", "duration": 60, "language": "en", "subtitles": {}, "automatic_captions": {"en-orig": [], "en": []}}


def clip(start=0, end=2, **more):
    return ClipCandidate(start=start, end=end, hook="", virality_score=5, reason="", **more)


def talk(seconds=60, line=5):
    words = "this is what I said.".split()
    return Transcript([
        Segment(s, s + line, " ".join(words), [Word(w, s + i * line / 5, s + (i + 1) * line / 5) for i, w in enumerate(words)])
        for s in range(0, seconds, line)
    ], seconds)


def small(tmp_path, **more):
    return Config(output_dir=tmp_path / "out", temp_dir=tmp_path / "temp", target_width=270, target_height=480, ffmpeg_preset="ultrafast", **more)


def make_video(path, size="320x180", seconds=3, *more):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=red:s={size}:r=10:d={seconds}", "-f", "lavfi", "-i", f"sine=d={seconds}",
         *more, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
        check=True,
    )
    return path


def fake_ytdlp(monkeypatch, *answers):
    """Stands in for yt-dlp. Each answer is an error, or a function that gets the command."""
    asked = []

    def answer(cmd, timeout, stop_event=None, cwd=None):
        asked.append(cmd)
        now = answers[min(len(asked), len(answers)) - 1]
        if callable(now):
            return subprocess.CompletedProcess(cmd, 0, now(cmd) or "", "")
        return subprocess.CompletedProcess(cmd, 1, "", now)

    monkeypatch.setattr(ytdlp_wrapper, "run", answer)
    monkeypatch.setattr(ytdlp_wrapper, "RETRY_PAUSE", 0)
    return asked


def info(cmd):
    return json.dumps(INFO)


def save(cmd):
    """What a download leaves behind."""
    place = Path(cmd[cmd.index("-o") + 1])
    if "--skip-download" in cmd:
        Path(f"{place}.en.vtt").write_text("WEBVTT\n\n00:00.000 --> 00:02.000\nhello there\n", encoding="utf-8")
    else:
        Path(str(place).replace("%(ext)s", "mp4")).write_bytes(b"video")


# Links

@pytest.mark.parametrize("url", [
    f"https://www.youtube.com/watch?v={ID}", f"youtube.com/watch?v={ID}&t=5s", f"https://www.youtube.com/watch?app=desktop&v={ID}",
    f"https://m.youtube.com/watch?v={ID}", f"https://music.youtube.com/watch?v={ID}", f"https://youtu.be/{ID}?si=x",
    f"https://www.youtube.com/live/{ID}?feature=share", f"https://www.youtube.com/shorts/{ID}", f" https://youtu.be/{ID} ",
])
def test_every_kind_of_youtube_link_works(url):
    assert validate_youtube_url(url) and extract_video_id(url) == ID


@pytest.mark.parametrize("url", ["", None, "https://example.com/watch?v=" + ID, f"https://evil.com/?u=youtube.com/watch?v={ID}", "https://youtu.be/short", f"--exec=x youtube.com/watch?v={ID}"])
def test_other_links_are_refused(url):
    assert not validate_youtube_url(url) and extract_video_id(url) is None


# Downloads

def test_a_link_from_a_playlist_downloads_one_video(tmp_path, monkeypatch):
    asked = fake_ytdlp(monkeypatch, info, save)
    result = YouTubeDownloader(tmp_path).download(f"https://www.youtube.com/watch?v={ID}&list=PL123")
    assert not any("list=" in part for cmd in asked for part in cmd)
    assert result.video_path.read_bytes() == b"video" and result.subtitle_path.exists()
    assert result.folder.parent == tmp_path


def test_a_refused_download_is_tried_again_with_a_new_link(tmp_path, monkeypatch):
    asked = fake_ytdlp(monkeypatch, info, "ERROR: unable to download video data: HTTP Error 403: Forbidden", save)
    assert YouTubeDownloader(tmp_path).download(f"https://youtu.be/{ID}").video_path.exists()
    assert "--load-info-json" in asked[1] and asked[2][-1].endswith(ID)


def test_a_failed_download_leaves_nothing_behind(tmp_path, monkeypatch):
    asked = fake_ytdlp(monkeypatch, info, "ERROR: [youtube] MDMM9MZNcco: Private video. Sign in if you've been granted access")
    with pytest.raises(DownloadError, match="private"):
        YouTubeDownloader(tmp_path).download(f"https://youtu.be/{ID}")
    assert len(asked) == 2 and list(tmp_path.iterdir()) == []


def test_missing_facts_about_a_video_are_not_a_problem(tmp_path, monkeypatch):
    fake_ytdlp(monkeypatch, lambda cmd: json.dumps({"title": None, "duration": None, "age_limit": None}), save)
    assert YouTubeDownloader(tmp_path).download(f"https://youtu.be/{ID}").duration == 0


@pytest.mark.parametrize("said,meaning", [
    ("WARNING: x\nERROR: [youtube] MDMM9MZNcco: Sign in to confirm you’re not a bot. Use --cookies-from-browser", "not a robot"),
    ("ERROR: [youtube] MDMM9MZNcco: Unable to download API page: [Errno 11001] getaddrinfo failed (caused by X)", "internet connection"),
    ("ERROR: unable to download video data: HTTP Error 403: Forbidden", "pip install -U yt-dlp"),
    ("ERROR: [youtube] MDMM9MZNcco: Something new", "^Something new$"),
    ("", "without saying why"),
])
def test_problems_are_explained(said, meaning):
    with pytest.raises(DownloadError, match=meaning):
        raise DownloadError(explain(said))


@pytest.mark.parametrize("facts,picked", [
    ({"language": "en", "subtitles": {"en": 1}, "automatic_captions": {"en-orig": 1}}, "en"),
    ({"language": "en-US", "subtitles": {"en-GB": 1, "fr": 1}}, "en-GB"),
    # YouTube offers an English translation of every video, but the voice is not English
    ({"language": "hi", "subtitles": {}, "automatic_captions": {"hi-orig": 1, "hi": 1, "en": 1}}, "hi-orig"),
    ({"language": "es-US", "subtitles": {"en": 1, "es": 1}, "automatic_captions": {"es-orig": 1}}, "es"),
    ({"language": None, "subtitles": {}, "automatic_captions": {"ja-orig": 1, "en": 1}}, "ja-orig"),
    ({"language": None, "subtitles": {"ja": 1}, "automatic_captions": {"en": 1}}, "ja"),
    ({"language": "hi", "subtitles": {"en": 1}, "automatic_captions": {"hi": 1, "en": 1}}, None),
    ({"language": None, "subtitles": {"live_chat": 1}, "automatic_captions": None}, None),
])
def test_captions_are_in_the_language_that_is_spoken(facts, picked):
    assert pick_captions(facts) == picked


def test_best_quality_is_what_a_clip_can_show():
    downloader = YouTubeDownloader(Path("."), 1080)
    assert downloader._format_options("best")[-1] == "res:1080"
    assert downloader._format_options("720")[-1] == "res:720"
    assert downloader._format_options("401")[1].startswith("401+bestaudio")


def test_the_page_offers_the_best_version_of_each_size():
    formats = web_server.get_video_formats({"formats": [
        {"format_id": "sb0", "height": 90, "vcodec": "none"},
        {"format_id": "bad", "height": 720, "vcodec": "vp9", "filesize_approx": None},
        {"format_id": "good", "height": 720, "vcodec": "avc1", "filesize": 5},
        {"format_id": "big", "height": 1080, "vcodec": "av01"},
    ]})
    assert [(f["format_id"], f["filesize"]) for f in formats] == [("big", 0), ("good", 5)]


# Running programs

def test_a_program_can_be_stopped_at_once():
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    began = time.monotonic()
    with pytest.raises(InterruptedError):
        run([sys.executable, "-c", "import time; time.sleep(60)"], timeout=60, stop_event=stop)
    with pytest.raises(subprocess.TimeoutExpired):
        run([sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.5)
    assert time.monotonic() - began < 20


def test_what_a_program_says_is_read_as_utf8():
    assert run([sys.executable, "-c", "print('¿日本?')"], timeout=60).stdout.strip() == "¿日本?"


# From start to finish

class Orchestrator(ClipperOrchestrator):
    """Everything real except YouTube and Whisper."""

    def __init__(self, config, transcript):
        super().__init__(config)
        self.whisper = SimpleNamespace(transcribe=lambda path, language=None, on_progress=None: transcript)


@needs_ffmpeg
def test_making_clips_again_keeps_the_first_ones_and_cleans_up(tmp_path):
    video = make_video(tmp_path / "talk.mp4", seconds=6)
    config = small(tmp_path)
    maker = Orchestrator(config, talk(6, 2))
    first = maker.run_from_file(video, 1, 2, 4, use_llm=False)
    second = maker.run_from_file(video, 1, 2, 4, use_llm=False)
    assert not first.errors and not second.errors
    assert first.folder.name == "talk" and second.folder.name == "talk_2"
    assert first.clips[0].output_path.exists() and second.clips[0].output_path.exists()
    assert json.loads((second.folder / "metadata.json").read_text(encoding="utf-8"))["clips"][0]["relative_path"] == "talk_2/clip_001.mp4"
    assert list(config.temp_dir.iterdir()) == []


@needs_ffmpeg
@pytest.mark.parametrize("problem", ["nothing said", "stopped", "broken video"])
def test_a_download_is_removed_even_when_no_clips_are_made(tmp_path, monkeypatch, problem):
    fake_ytdlp(monkeypatch, info, save)
    config = small(tmp_path)
    maker = Orchestrator(config, Transcript())
    stop = threading.Event()
    if problem == "nothing said":
        monkeypatch.setattr(maker.vtt_parser, "parse", lambda path: Transcript())
    if problem == "stopped":
        with pytest.raises(InterruptedError):
            maker.run(f"https://youtu.be/{ID}", use_llm=False, stop_event=stop, progress_callback=lambda stage, part: part >= 0.45 and stop.set())
    else:
        result = maker.run(f"https://youtu.be/{ID}", use_llm=False)
        assert not result.clips and result.errors
        assert problem != "nothing said" or "Nobody seems to speak" in result.errors[0]
    assert list(config.temp_dir.iterdir()) == [] and list(config.output_dir.iterdir()) == []


def test_old_leftovers_are_removed_but_new_uploads_stay(tmp_path):
    for name, hours in {"local_old": 30, "yt_old": 30, "render_old": 30, "local_new": 1, "my_files": 99}.items():
        (tmp_path / name).mkdir()
        os.utime(tmp_path / name, (time.time() - hours * 3600,) * 2)
    remove_old_leftovers(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["local_new", "my_files"]


# Unusual videos

def colours(video, *points):
    """The colour of some points in the first picture."""
    size = 270 * 480 * 3
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    assert len(raw) == size
    return ["".join("RGB"[i] for i in range(3) if raw[(y * 270 + x) * 3 + i] > 128) for x, y in points]


@needs_ffmpeg
def test_a_very_tall_video_is_not_cut_off(tmp_path):
    # A green line along the top of a phone screen that is taller than 9:16
    video = make_video(tmp_path / "tall.mp4", "270x640", 2, "-vf", "drawbox=0:0:iw:40:0x00ff00:fill")
    made = FFmpegPipeline(small(tmp_path)).render(video, clip(), [], tmp_path / "out" / "c.mp4")
    assert made.success, made.error
    assert colours(made.output_path, (135, 10), (135, 240)) == ["G", "R"]


@needs_ffmpeg
def test_stretched_pixels_keep_their_shape(tmp_path):
    # Stored as 4:3 but meant to be shown as 16:9
    video = make_video(tmp_path / "dvd.mp4", "720x480", 2, "-vf", "drawbox=0:0:iw:60:0x00ff00:fill,setsar=32/27")
    made = FFmpegPipeline(small(tmp_path)).render(video, clip(), [], tmp_path / "out" / "c.mp4")
    # 270 wide and 16:9 is 152 high, so it starts at 164. As 4:3 it would start at 150
    assert made.success and colours(made.output_path, (135, 172), (135, 192), (135, 158)) != ["R", "R", "R"]
    assert colours(made.output_path, (135, 176))[0] == "G"


@needs_ffmpeg
def test_awkward_folder_names_and_endless_titles(tmp_path):
    folder = tmp_path / "it's, [a] test; 100% 日本"
    folder.mkdir()
    video = make_video(folder / "it's a [video].mp4", seconds=2)
    made = FFmpegPipeline(small(folder)).render(video, clip(title="T" * 50000, description="D" * 50000), [], folder / "out" / "c.mp4")
    assert made.success, made.error


@needs_ffmpeg
def test_only_one_sound_track_and_no_leftovers(tmp_path):
    video = make_video(tmp_path / "two.mp4", "320x180", 2, "-map", "0:v", "-map", "1:a", "-map", "1:a")
    config = small(tmp_path)
    made = FFmpegPipeline(config).render(video, clip(), [], tmp_path / "out" / "c.mp4")
    kinds = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(made.output_path)], capture_output=True, text=True).stdout.split()
    assert sorted(kinds) == ["audio", "video"] and list(config.temp_dir.iterdir()) == []


def test_stop_ends_a_long_step_and_also_counts_for_a_quick_one():
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    began = time.monotonic()
    with pytest.raises(InterruptedError):
        run([sys.executable, "-c", "import time; time.sleep(60)"], timeout=90, stop_event=stop)
    assert time.monotonic() - began < 20

    class SetWhileItRan:
        asked = 0

        def is_set(self):
            self.asked += 1
            return self.asked > 1

    with pytest.raises(InterruptedError):
        run([sys.executable, "-c", "pass"], timeout=60, stop_event=SetWhileItRan())
    assert run([sys.executable, "-c", "print(1)"], timeout=60, stop_event=threading.Event()).stdout.strip() == "1"


@needs_ffmpeg
def test_stopping_ends_a_render_and_leaves_no_half_clip(tmp_path):
    video = make_video(tmp_path / "v.mp4", seconds=2)
    config = small(tmp_path)
    stop = threading.Event()
    stop.set()
    config.ffmpeg_preset, config.target_width, config.target_height = "veryslow", 1080, 1920
    with pytest.raises(InterruptedError):
        FFmpegPipeline(config).render(video, clip(), [], tmp_path / "out" / "c.mp4", stop)
    assert list((tmp_path / "out").iterdir()) == [] and list(config.temp_dir.iterdir()) == []


@needs_ffmpeg
@pytest.mark.skipif(os.name != "nt", reason="about Windows accounts")
def test_a_finished_clip_can_be_opened_like_any_other_file(tmp_path):
    video = make_video(tmp_path / "v.mp4", seconds=1)
    made = FFmpegPipeline(small(tmp_path)).render(video, clip(0, 1), [], tmp_path / "out" / "c.mp4")
    (tmp_path / "out" / "plain.txt").write_text("x")

    def rights(path):
        lines = subprocess.run(["icacls", path.name], cwd=path.parent, capture_output=True, text=True).stdout.replace(path.name, "").splitlines()
        return {line.strip().replace("(I)", "") for line in lines if ":" in line and ";" not in line}

    assert rights(made.output_path) == rights(tmp_path / "out" / "plain.txt")


# Captions

def test_sounds_and_speaker_marks_are_not_captions(tmp_path):
    file = tmp_path / "x.vtt"
    file.write_text("WEBVTT\n\n00:00.000 --> 00:02.000\n[Music]\n\n00:02.000 --> 00:04.000\n&gt;&gt; hello [loud applause] there\n\n00:04.000 --> 00:05.000\n♪ la la ♪\n", encoding="utf-8")
    assert [s.text for s in VTTParser().parse(file).segments] == ["hello there", "la la"]


def lines_of(text, tmp_path):
    parts = text.split()
    words = [Word(p, i * 4 / len(parts), (i + 1) * 4 / len(parts)) for i, p in enumerate(parts)]
    captions = CaptionGenerator(small(tmp_path), use_llm=False).generate(Transcript([Segment(0, 4, text, words)], 4), clip(0, 4))
    made = ASSGenerator().generate(captions, tmp_path / "a.ass").read_text(encoding="utf-8-sig")
    return captions, [line.split(",", 9)[9] for line in made.splitlines() if line.startswith("Dialogue")]


def test_japanese_is_cut_into_lines_that_fit(tmp_path):
    text = "今日はとても良い天気ですから公園に行きましょう"
    captions, lines = lines_of(text, tmp_path)
    assert "".join(c.text for c in captions) == text and all(len(c.text) <= 12 for c in captions)
    assert lines[0] == "{\\c&H0000FFFF&}今日はと{\\r}ても良い天気です"
    assert captions[-1].end == pytest.approx(4)


def test_arabic_starts_on_the_right(tmp_path):
    _, lines = lines_of("مرحبا بكم في هذا", tmp_path)
    assert lines[0] == "بكم في هذا {\\c&H0000FFFF&}مرحبا{\\r}"
    assert lines[1] == "في هذا {\\c&H0000FFFF&}بكم{\\r} مرحبا"


# AI

def test_changing_the_provider_changes_the_model():
    config = Config(llm_provider="antigravity", llm_model="claude-sonnet-4-5-thinking")
    config.use_provider("gemini")
    assert config.llm_model == "gemini-2.5-flash"
    config.use_provider("openai", "gpt-4o")
    assert config.openai_model == "gpt-4o"
    with pytest.raises(ValueError, match="Unknown AI provider"):
        config.use_provider("nonsense")


def test_clips_from_the_ai_get_the_length_asked_for():
    assert (fit_length(clip(5, 10), talk(), 15, 30).start, fit_length(clip(5, 10), talk(), 15, 30).end) == (5, 20)
    assert fit_length(clip(0, 55), talk(), 15, 30).end == 30
    assert fit_length(clip(5, 25), talk(), 15, 30).end == 25
    assert fit_length(clip(50, 55), talk(), 15, 30) is None


def test_the_ai_sees_the_end_of_an_hour_long_video(tmp_path):
    text = LLMClipSelector(small(tmp_path))._format_transcript(talk(3600))
    assert "[3595.0s - 3600.0s]" in text and "truncated" not in text


@needs_ffmpeg
def test_without_an_answer_the_ai_is_asked_only_once_and_the_person_is_told(tmp_path, monkeypatch):
    video = make_video(tmp_path / "talk.mp4", seconds=6)
    maker = Orchestrator(small(tmp_path), talk(6, 2))
    monkeypatch.setattr(maker.llm_selector, "_call_llm", lambda prompt: (_ for _ in ()).throw(RuntimeError("no key")))
    monkeypatch.setattr(maker.caption_generator, "_call_llm", lambda prompt: pytest.fail("asked again"))
    result = maker.run_from_file(video, 1, 2, 4, use_llm=True)
    assert len(result.clips) == 1 and "no key" in result.errors[0]


@needs_ffmpeg
def test_a_run_without_an_account_never_opens_the_sign_in_page(tmp_path, monkeypatch):
    class NobodySignedIn:
        def is_authenticated(self):
            return False

        def authenticate(self, timeout=0):
            pytest.fail("the sign-in page was opened")

    monkeypatch.setattr("clipper.llm.antigravity_client.AntigravityClient", NobodySignedIn)
    video = make_video(tmp_path / "talk.mp4", seconds=6)
    result = Orchestrator(small(tmp_path, llm_provider="antigravity"), talk(6, 2)).run_from_file(video, 1, 2, 4, use_llm=True)
    assert len(result.clips) == 1
    assert "no Antigravity account is connected" in result.errors[0] and "built-in rules" in result.errors[0]


# Posting to YouTube

def test_uploads_only_contain_what_youtube_accepts(tmp_path, monkeypatch):
    sent = {}

    class Service:
        def videos(self):
            return self

        def insert(self, part, body, media_body):
            sent.update(body["snippet"])
            media_body.stream().close()
            return SimpleNamespace(next_chunk=lambda num_retries=0: (None, {"id": "x"}))

    monkeypatch.setattr("clipper.uploader.youtube.build", lambda *a, **k: Service())
    uploader = YouTubeUploader(tmp_path)
    uploader.creds = SimpleNamespace(valid=True)
    (tmp_path / "c.mp4").write_bytes(b"x")
    uploader.upload_video(tmp_path / "c.mp4", "", "a <b> " + "é" * 6000, ["#one", "One", "two words"])
    assert sent["title"] == "ClipperVX Clip" and sent["tags"] == ["one", "two words"]
    assert "<" not in sent["description"] and len(sent["description"].encode()) <= 5000
    uploader.upload_video(tmp_path / "c.mp4", "<" + "t" * 200, "", [])
    assert sent["title"] == "t" * 100
    assert sum(len(t) + 1 for t in fitting_tags([f"#hashtag{i}" for i in range(100)])) <= 500


# Command line

@pytest.mark.parametrize("words,problem", [
    ([], "either --url or --file"),
    (["--url", "https://example.com"], "Invalid YouTube URL"),
    (["--file", "nothing.mp4"], "There is no file"),
    (["--url", f"https://youtu.be/{ID}", "--min-length", "90"], "is more than"),
    (["--url", f"https://youtu.be/{ID}", "--llm", "nonsense"], "Unknown AI provider"),
])
def test_the_command_line_explains_mistakes(words, problem):
    result = CliRunner().invoke(cli.app, ["run", *words])
    assert result.exit_code == 1 and problem in " ".join(result.output.split())


@needs_ffmpeg
def test_the_command_line_takes_a_file_and_survives_a_plain_text_log(tmp_path):
    video = make_video(tmp_path / "talk [bold].mp4", seconds=6)
    code = (
        "import sys; from types import SimpleNamespace as N; from clipper import cli, orchestrator; from tests.test_engine import talk\n"
        "orchestrator.WhisperTranscriber = lambda **k: N(transcribe=lambda path, language=None, on_progress=None: talk(6, 2))\n"
        "sys.argv = ['clipper', 'run', '--file', sys.argv[1], '--clips', '1', '--min-length', '2', '--max-length', '4', '--no-llm']; cli.app()"
    )
    root = Path(orchestrator.__file__).parent.parent
    result = subprocess.run(
        [sys.executable, "-c", code, str(video)], cwd=tmp_path, capture_output=True, timeout=120,
        env={**os.environ, "PYTHONPATH": str(root), "PYTHONIOENCODING": "cp1252"},
    )
    assert result.returncode == 0, result.stdout.decode("cp1252") + result.stderr.decode("cp1252")
    assert b"clip_001.mp4" in result.stdout and b"[bold]" in result.stdout
