# ClipperVX

ClipperVX turns a long video into short vertical clips with captions, ready for YouTube Shorts, Reels or TikTok. It runs on your own computer: give it a video file or a YouTube link, and it writes down what is said, picks the moments worth keeping and burns in captions that light up word by word.

It works without any account or key. An AI can pick the moments and write the titles if you connect one.

![The ClipperVX page with three finished clips](assets/page.webp)

<img src="assets/clip.webp" alt="One frame of a finished clip: the whole picture in the middle, a blurred copy behind it and a caption below" width="270">

One frame of a finished clip, 1080 by 1920. The whole picture stays visible, with a blurred copy of it filling the rest.

## Install

You need Python 3.11 or newer and FFmpeg. For YouTube links, install [Deno](https://deno.com) too: without it yt-dlp warns that some formats can be missing.

### Windows (PowerShell)

```powershell
winget install Python.Python.3.13 Git.Git Gyan.FFmpeg DenoLand.Deno
```

Close PowerShell, open it again, then:

```powershell
git clone https://github.com/harshraj001/ClipperVX.git
cd ClipperVX
python -m venv venv
venv\Scripts\activate
pip install -e .
```

If PowerShell says that running scripts is disabled, run `Set-ExecutionPolicy -Scope Process Bypass` and repeat the `activate` line. That only counts for this window.

### macOS

```bash
brew install python git ffmpeg-full deno
export PATH="$(brew --prefix ffmpeg-full)/bin:$PATH"
git clone https://github.com/harshraj001/ClipperVX.git
cd ClipperVX
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

The plain `ffmpeg` of Homebrew cannot draw captions, which is why this uses `ffmpeg-full`. Add the `export` line to `~/.zshrc` to keep it.

### Linux (Debian, Ubuntu)

```bash
sudo apt install python3 python3-venv git ffmpeg
git clone https://github.com/harshraj001/ClipperVX.git
cd ClipperVX
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

## First run

```bash
clipper gui
```

The page opens at http://localhost:5000. Choose a video, press **Make clips**, and download the clips when they are done. They are also saved in the `output` folder.

- The first video takes longer, because the speech model (about 150 MB) is downloaded once.
- On a Mac, AirPlay may already use port 5000. Use `clipper gui --port 5050` then.
- Next time, go to the `ClipperVX` folder, run the `activate` line again and then `clipper gui`.

## What needs a key

| What | Needs |
|------|-------|
| Clips and captions from a video file or a YouTube link | Nothing |
| An AI that picks the moments and writes titles, descriptions and hashtags | A key from [Google Gemini](https://aistudio.google.com/apikey) or [OpenAI](https://platform.openai.com/api-keys), or a Google account through Antigravity |
| Posting to YouTube from the page | Your own Google Cloud project, see [below](#post-to-youtube) |

Without an AI, built-in rules look for questions, stories and strong openings.

Pick the AI under **Settings** in the page. Keys typed there are kept in your browser. You can also set `GEMINI_API_KEY` or `OPENAI_API_KEY` before you start ClipperVX. The AI is sent the words of the video, never the video itself.

**Antigravity** signs in with a Google account and costs nothing, but it is not an official way to use these models. Google can change it or block accounts that use it, so do not use an account you cannot do without.

## Command line

```bash
clipper run --url "https://www.youtube.com/watch?v=VIDEO_ID" --clips 3 --no-llm
clipper run --help
```

Leave out `--no-llm` to let an AI pick, with `--llm gemini` or `--llm openai` and the key set as above.

## Open it from another device

Only your own computer can open the page. To allow others on your network, set a password first. The user name can be anything.

```bash
# macOS and Linux
CLIPPER_PASSWORD="choose-one" clipper gui --host 0.0.0.0
```

```powershell
# Windows
$env:CLIPPER_PASSWORD = "choose-one"
clipper gui --host 0.0.0.0
```

Behind a proxy with its own name, also set `CLIPPER_ALLOWED_HOSTS="clips.example.com"`, or a password.

## Post to YouTube

ClipperVX posts through a Google Cloud project of your own:

1. Create a project in the [Google Cloud Console](https://console.cloud.google.com/) and enable **YouTube Data API v3**.
2. On the **OAuth consent screen**, add your Google address as a test user.
3. Under **Credentials**, create an **OAuth client ID** of the type *Web application* with this redirect address: `http://localhost:5000/api/auth/youtube/callback`
4. Download the JSON file, name it `client_secrets.json` and put it in the `configs` folder.
5. In the page, open **Settings** and press **Connect YouTube**. Google warns that the app is not verified, because it is your own.

**Post to YouTube** on a clip uploads it as unlisted. **Schedule all on YouTube** uploads every clip as private: the first goes public in about an hour and the others follow one hour apart, each up to 15 minutes earlier or later.

## Change the defaults

`configs/defaults.yaml` holds the caption size, colour and position, the Whisper model, the video quality and more.

To add a caption font, put the file in `fonts/` and add a line for it to `AVAILABLE_FONTS` in `clipper/config.py`.

## Development

```bash
pip install -e ".[test]"
pytest
```

The steps of a run are in `clipper/orchestrator.py`: download, transcribe, pick, caption, render. The page is in `clipper/web/`, and the checks that keep it private are in `clipper/web_security.py`.

## License

MIT, see [LICENSE](LICENSE). The fonts in `fonts/` have their own licenses.

Built on [yt-dlp](https://github.com/yt-dlp/yt-dlp), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [FFmpeg](https://ffmpeg.org/).
