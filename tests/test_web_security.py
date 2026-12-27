"""The web page can read files and use accounts, so these tests try to break in."""

import io
import json
from pathlib import Path

import pytest

from clipper import web_server
from clipper.config import Config
from clipper.web_security import check_can_listen


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPPER_PASSWORD", raising=False)
    monkeypatch.delenv("CLIPPER_ALLOWED_HOSTS", raising=False)
    config = Config(output_dir=tmp_path / "output", temp_dir=tmp_path / "temp")
    monkeypatch.setattr(web_server.Config, "load_default", classmethod(lambda cls: config))
    monkeypatch.setattr(web_server, "JOBS_FILE", tmp_path / "home" / "jobs.json")
    started = []
    monkeypatch.setattr(web_server, "run_processing", lambda *args: started.append(args))
    web_server.processing_jobs.clear()
    (tmp_path / "secret.mp4").write_bytes(b"secret")
    clip = config.output_dir / "abc" / "clip_001.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"0123456789")
    client = web_server.app.test_client()
    client.started, client.folder = started, tmp_path
    return client


def test_serves_a_clip_and_parts_of_it(web):
    assert web.get("/output/abc/clip_001.mp4").data == b"0123456789"
    part = web.get("/output/abc/clip_001.mp4", headers={"Range": "bytes=2-4"})
    assert (part.status_code, part.data) == (206, b"234")


@pytest.mark.parametrize("path", ["../secret.mp4", "..%2fsecret.mp4", "abc/../../secret.mp4", "..%5csecret.mp4", "abc/..%5c..%5csecret.mp4", "{abs}", "%2f{abs}", "abc/metadata.json"])
@pytest.mark.parametrize("folder", ["output", "thumbnails"])
def test_never_leaves_the_folder(web, folder, path):
    answer = web.get(f"/{folder}/" + path.format(abs=(web.folder / "secret.mp4").as_posix()), follow_redirects=True)
    assert answer.status_code in (400, 404) and b"secret" != answer.data


def test_only_processes_uploaded_files(web):
    def process(**data):
        return web.post("/api/process", json={"title": "x", **data})

    assert process(local_path=str(web.folder / "secret.mp4")).status_code == 400
    assert process(local_path=str(web.folder / "temp" / ".." / "secret.mp4")).status_code == 400
    assert process(local_path="\0").status_code == 400
    assert process(url="https://example.com/x").status_code == 400
    assert process(url="https://youtu.be/abcdefghijk", quality="best;rm").status_code == 400
    assert process(url="https://youtu.be/abcdefghijk", font="../x").status_code == 400
    assert not web.started
    assert process(url="https://youtu.be/abcdefghijk", clips="9999", video_id="../../x").status_code == 200
    job_id, *_ = web.started[0]
    assert job_id.startswith("abcdefghijk_") and web.started[0][4] == 20
    assert web_server.processing_jobs[job_id]["wanted"] == 20


def test_upload(web):
    def upload(name):
        return web.post("/api/upload", data={"video": (io.BytesIO(b"not a real video"), name)})

    assert upload("page.html").status_code == 400
    saved = upload("वीडियो.mp4").get_json()
    assert saved["title"] == "वीडियो.mp4" and Path(saved["path"]).name == "video.mp4"
    assert Path(saved["path"]).resolve().is_relative_to((web.folder / "temp").resolve())
    assert web.post("/api/process", json={"local_path": saved["path"], "video_id": saved["video_id"]}).status_code == 200


def test_other_websites_cannot_use_it(web):
    assert web.get("/api/jobs", headers={"Host": "evil.example"}).status_code == 403
    assert web.delete("/api/jobs", headers={"Origin": "https://evil.example"}).status_code == 403
    assert web.post("/api/auth/youtube/logout", headers={"Origin": "null"}).status_code == 403
    assert web.delete("/api/jobs", headers={"Origin": "http://localhost"}).status_code == 200


def test_password(web, monkeypatch):
    monkeypatch.setenv("CLIPPER_PASSWORD", "correct horse")
    assert web.get("/api/jobs").status_code == 401
    assert web.get("/api/jobs", auth=("me", "wrong")).status_code == 401
    assert web.get("/api/jobs", auth=("me", "correct horse"), headers={"Host": "clips.example.com"}).status_code == 200


def test_refuses_to_open_to_the_network_without_a_password(monkeypatch):
    monkeypatch.delenv("CLIPPER_PASSWORD", raising=False)
    check_can_listen("127.0.0.1", debug=True)
    check_can_listen("localhost")
    with pytest.raises(RuntimeError):
        check_can_listen("0.0.0.0")
    monkeypatch.setenv("CLIPPER_PASSWORD", "x")
    check_can_listen("0.0.0.0")
    with pytest.raises(RuntimeError):
        check_can_listen("0.0.0.0", debug=True)


def test_jobs_survive_and_unfinished_ones_are_marked(web):
    jobs = {"a": {"id": "a", "status": "processing"}, "b": {"id": "b", "status": "complete", "title": "हिंदी"}}
    web_server.save_jobs(jobs)
    again = web_server.interrupted(web_server.load_jobs())
    assert again["a"]["status"] == "error" and again["b"] == jobs["b"]
    assert json.loads(web_server.JOBS_FILE.read_text(encoding="utf-8"))["b"]["title"] == "हिंदी"


def test_titles_are_never_put_in_the_page_as_code():
    script = (Path(web_server.__file__).parent / "web/static/js/app.js").read_text(encoding="utf-8")
    for risky in ("${clip.hook", ">${clip.filename}", "=\"${clip.filename}", "${job.title", "${job.font", "] ${message}</div>"):
        assert risky not in script
