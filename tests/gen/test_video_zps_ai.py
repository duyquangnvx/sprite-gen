# SPDX-License-Identifier: Apache-2.0
"""`sprite-gen video --provider zps-ai`: one MiniMax-H3 first/last-frame job through the `zps-ai` CLI login.

The CLI is a fake standing in for the binary (`zps_ai._spawn`): nothing here runs the real `zps-ai` or reaches the
network. What is pinned: the job sent (its inputs, length, size and the prompt in the FL format), the clip published
and reported, every flag the service cannot take refused before anything is sent, and a job left running named so
`video-resume` downloads it instead of buying it again."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from sprite_gen.gen import video, zps_ai

UID = "0123456789abcdef0123456789abcdef"
SEED = 4242
MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64
PROMPT = "2D game sprite animation. The knight swings its sword once."


class FakeCli:
    """`zps-ai` as sprite-gen calls it: send a job, wait for it and download it, show its parameters."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.prompts: list[str] = []
        self.clip = MP4
        self.wait_fails: str | None = None
        self.wait_times_out = False
        self.wait_drops = False
        self.submit_times_out = False
        self.submit_says: str | None = None
        self.show_times_out = False

    def __call__(self, argv: list[str], *, env: dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
        args = argv[1:]
        self.calls.append(args)
        if args[:3] == ["call", "video", "/send-fl"]:
            if self.submit_times_out:
                raise subprocess.TimeoutExpired(argv, timeout)
            if self.submit_says:
                return subprocess.CompletedProcess(argv, 1, "", self.submit_says)
            prompt = next(a for a in args if a.startswith("prompt=@"))
            self.prompts.append(Path(prompt.removeprefix("prompt=@")).read_text(encoding="utf-8"))
            return subprocess.CompletedProcess(argv, 0, json.dumps({"uid": UID, "status": "queued"}), "")
        if args[:2] == ["jobs", "wait"]:
            if self.wait_times_out:
                raise subprocess.TimeoutExpired(argv, timeout)
            if self.wait_fails or self.wait_drops:
                return subprocess.CompletedProcess(argv, 1, "", self.wait_fails or "error: connection reset")
            folder = Path(args[args.index("-o") + 1])
            folder.mkdir(parents=True, exist_ok=True)
            clip = folder / f"video-{UID[:8]}-out0.mp4"
            clip.write_bytes(self.clip)
            return subprocess.CompletedProcess(argv, 0, json.dumps([{"path": str(clip), "bytes": len(self.clip)}]), "")
        if args[:2] == ["jobs", "show"]:
            if self.show_times_out:
                raise subprocess.TimeoutExpired(argv, timeout)
            shown = ({"status": "error", "error": self.wait_fails} if self.wait_fails else
                     {"status": "processing"} if self.wait_drops else {"status": "completed", "params": {"seed": SEED}})
            return subprocess.CompletedProcess(argv, 0, json.dumps(shown), "")
        raise AssertionError(f"unexpected zps-ai call: {args}")

    def sent(self) -> list[str]:
        return next(c for c in self.calls if c[:3] == ["call", "video", "/send-fl"])


@pytest.fixture
def cli(monkeypatch) -> FakeCli:
    fake = FakeCli()
    monkeypatch.setattr(zps_ai, "_spawn", fake)
    return fake


def _still(path: Path) -> Path:
    Image.new("RGB", (64, 64), (0, 255, 0)).save(path)
    return path


def _request(tmp_path: Path, **kwargs) -> video.VideoRequest:
    fields = {"image": _still(tmp_path / "canvas.png"), "prompt": PROMPT, "out": tmp_path / "clip.mp4", "duration": 3,
              "resolution": "720p", "model": None, "provider": "zps-ai", **kwargs}
    return video.VideoRequest(**fields)


def test_a_first_and_last_frame_film_one_fl_job_and_publish_its_mp4(cli, tmp_path):
    end = _still(tmp_path / "canvas.end.png")
    result = video.generate_video(_request(tmp_path, last_frame=end))

    sent = cli.sent()
    assert f"first_frame@={tmp_path / 'canvas.png'}" in sent
    assert f"last_frame@={end}" in sent
    assert "duration:=3" in sent
    assert not any(a.startswith("resolution") for a in sent)
    assert (tmp_path / "clip.mp4").read_bytes() == MP4
    assert result.provider == "zps-ai"
    assert result.request_id == UID
    assert result.mode == video.MODE_FIRST_LAST
    assert result.extra["seed"] == SEED


def test_the_prompt_is_sent_in_the_fl_format_with_both_pictures_aligned(cli, tmp_path):
    video.generate_video(_request(tmp_path, last_frame=_still(tmp_path / "end.png")))

    sent = cli.prompts[0]
    anchor, description, sound, music = sent.strip().split("\n\n")
    assert anchor == ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with "
                      "the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the 3.00-second "
                      "mark of the target video.")
    assert description.startswith(f"integrated_multimodal_description: [Shot 1] {PROMPT}")
    assert "<Picture 1>" in description and "<Picture 2>" in description
    assert sound == "overall_soundscape: N/A"
    assert music == "non_diegetic_music: N/A"


def test_a_still_alone_is_the_first_frame_and_no_last_frame_is_sent(cli, tmp_path):
    video.generate_video(_request(tmp_path))

    assert not any(a.startswith("last_frame") for a in cli.sent())
    anchor, description = cli.prompts[0].split("\n\n")[:2]
    assert anchor == ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) "
                      "is fully referenced.")
    assert "<Picture 2>" not in description


def test_a_last_frame_alone_is_picture_1_at_the_clip_s_end(cli, tmp_path):
    end = _still(tmp_path / "end.png")
    video.generate_video(_request(tmp_path, image=None, last_frame=end))

    sent = cli.sent()
    assert f"last_frame@={end}" in sent and not any(a.startswith("first_frame") for a in sent)
    assert cli.prompts[0].startswith("How the reference pictures align with the target video — <Picture 1> "
                                     "(from [Shot 1]) aligns with the 3.00-second mark of the target video.")


def test_480p_is_sent_as_the_short_side(cli, tmp_path):
    video.generate_video(_request(tmp_path, resolution="480p"))

    assert "resolution:=480" in cli.sent()


@pytest.mark.parametrize("change, said", [
    ({"resolution": "1080p"}, "--resolution"),
    ({"model": "minimax-h3"}, "--model"),
    ({"aspect_ratio": "16:9"}, "--aspect-ratio"),
    ({"generate_audio": True}, "--audio"),
    ({"direction": "side"}, "--direction side"),
    ({"duration": 16}, "--duration"),
])
def test_what_the_service_cannot_take_is_refused_before_anything_is_sent(cli, tmp_path, change, said):
    with pytest.raises(SystemExit, match=said):
        video.generate_video(_request(tmp_path, **change))
    assert cli.calls == []


def test_a_reference_is_refused_before_anything_is_sent(cli, tmp_path):
    with pytest.raises(SystemExit, match="--reference"):
        video.generate_video(_request(tmp_path, reference_images=[_still(tmp_path / "ref.png")]))
    assert cli.calls == []


def test_a_job_that_fails_ends_the_run_with_what_zps_ai_said(cli, tmp_path):
    cli.wait_fails = "error: job 0123456789ab failed: CUDA out of memory"

    with pytest.raises(SystemExit, match="CUDA out of memory") as refused:
        video.generate_video(_request(tmp_path))
    assert not isinstance(refused.value, video.GenerationUnfinished)
    assert not (tmp_path / "clip.mp4").exists()


def test_a_wait_that_runs_out_of_time_names_the_job_for_video_resume(cli, tmp_path):
    cli.wait_times_out = True

    with pytest.raises(video.GenerationUnfinished) as stopped:
        video.generate_video(_request(tmp_path))
    assert stopped.value.request_id == UID
    assert f"video-resume --provider zps-ai --request-id {UID}" in str(stopped.value)
    assert stopped.value.to_dict()["provider"] == "zps-ai"


def test_a_wait_cut_off_while_the_job_runs_names_the_job_for_video_resume(cli, tmp_path):
    cli.wait_drops = True

    with pytest.raises(video.GenerationUnfinished) as stopped:
        video.generate_video(_request(tmp_path))
    assert stopped.value.request_id == UID


def test_bytes_that_are_not_an_mp4_are_left_for_video_resume(cli, tmp_path):
    cli.clip = b"<html>gateway error</html>"

    with pytest.raises(video.GenerationUnfinished, match="not an mp4"):
        video.generate_video(_request(tmp_path))
    assert not (tmp_path / "clip.mp4").exists()


def test_a_submit_that_runs_out_of_time_says_where_to_find_a_job_it_may_have_queued(cli, tmp_path):
    cli.submit_times_out = True

    with pytest.raises(SystemExit, match="zps-ai jobs") as stopped:
        video.generate_video(_request(tmp_path))
    assert "video-resume --provider zps-ai" in str(stopped.value)


def test_a_clip_downloaded_is_published_when_its_seed_cannot_be_read(cli, tmp_path):
    cli.show_times_out = True

    result = video.generate_video(_request(tmp_path))

    assert (tmp_path / "clip.mp4").read_bytes() == MP4
    assert result.extra["seed"] is None
    assert "jobs show" in result.extra["seed_unread"]


def test_what_zps_ai_said_is_quoted_with_keys_masked(cli, tmp_path):
    key = "sk-" + "a1b2c3d4" * 4
    cli.submit_says = f"error: 401 token {key} rejected"

    with pytest.raises(SystemExit, match="401") as refused:
        video.generate_video(_request(tmp_path))
    assert key not in str(refused.value)


def test_video_resume_downloads_the_job_and_sends_none(cli, tmp_path):
    result = video.resume_video(video.ResumeRequest(UID, tmp_path / "clip.mp4", provider="zps-ai"))

    assert not any(c[:2] == ["call", "video"] for c in cli.calls)
    assert (tmp_path / "clip.mp4").read_bytes() == MP4
    assert result.request_id == UID and result.provider == "zps-ai" and result.mode == video.MODE_RESUME


def test_without_the_cli_the_run_says_how_to_get_it(monkeypatch, tmp_path):
    def missing(argv, *, env, timeout):
        raise FileNotFoundError(argv[0])
    monkeypatch.setattr(zps_ai, "_spawn", missing)

    with pytest.raises(SystemExit, match="zps-ai doctor"):
        video.generate_video(_request(tmp_path))


def test_the_video_command_takes_zps_ai_and_reports_it(cli, tmp_path):
    report = tmp_path / "clip.report.json"
    rc = video.main(["--provider", "zps-ai", "--image", str(_still(tmp_path / "canvas.png")), "--prompt", PROMPT,
                     "--out", str(tmp_path / "clip.mp4"), "--duration", "3", "--resolution", "720p", "--no-audio",
                     "--report", str(report)])

    assert rc == 0
    payload = json.loads(report.read_text())
    assert payload["provider"] == "zps-ai" and payload["request_id"] == UID


@pytest.mark.parametrize("verb", [video.run_extend, video.run_edit])
def test_extend_and_edit_stay_grok_s(cli, verb, tmp_path):
    clip = tmp_path / "in.mp4"
    clip.write_bytes(MP4)
    with pytest.raises(SystemExit, match="grok"):
        verb(provider="zps-ai", video=clip, prompt="x", out=tmp_path / "o.mp4")
    assert cli.calls == []


def test_with_subscription_logins_off_no_zps_ai_cli_is_run(cli, tmp_path, monkeypatch):
    monkeypatch.setenv("SPRITE_GEN_LOGINS", "off")

    with pytest.raises(SystemExit, match="SPRITE_GEN_LOGINS=off"):
        video.generate_video(_request(tmp_path))
    assert cli.calls == []
