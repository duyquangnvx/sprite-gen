# SPDX-License-Identifier: Apache-2.0
"""`sprite-gen gen --provider zps-ai`: one picture from ZPS's AI portal through the `zps-ai` CLI login.

The CLI is a fake standing in for the binary (`zps_ai._spawn`): nothing here runs the real `zps-ai` or reaches the
network. What is pinned: the job sent (a prompt alone, or with references, and its size), the PNG published and
reported, what the service cannot take refused before anything is sent, and a job this run stopped waiting for named."""
from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from sprite_gen import cli, gen
from sprite_gen.gen import zps_ai
from sprite_gen.gen.base import PROVIDER_ZPS_AI, GenTimeoutError

UID = "fedcba9876543210fedcba9876543210"
SEED = 777


def _png(size: tuple[int, int] = (16, 12)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (255, 0, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeCli:
    """`zps-ai` as sprite-gen calls it for a picture: queue it, wait for it and download it, show it."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.prompts: list[str] = []
        self.wait_times_out = False
        self.wait_lists_nothing = False

    def __call__(self, argv: list[str], *, env: dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
        args = argv[1:]
        self.calls.append(args)
        if args[:2] == ["call", "image"]:
            prompt = next(a for a in args if a.startswith("prompt=@"))
            self.prompts.append(Path(prompt.removeprefix("prompt=@")).read_text(encoding="utf-8"))
            return subprocess.CompletedProcess(argv, 0, json.dumps({"uid": UID, "status": "queued"}), "")
        if args[:2] == ["jobs", "wait"]:
            if self.wait_times_out:
                raise subprocess.TimeoutExpired(argv, timeout)
            if self.wait_lists_nothing:
                return subprocess.CompletedProcess(argv, 0, "[]", "")
            folder = Path(args[args.index("-o") + 1])
            folder.mkdir(parents=True, exist_ok=True)
            picture = folder / f"image-{UID[:8]}-out0.png"
            picture.write_bytes(_png())
            return subprocess.CompletedProcess(argv, 0, json.dumps([{"path": str(picture), "bytes": 1}]), "")
        if args[:2] == ["jobs", "show"]:
            return subprocess.CompletedProcess(argv, 0, json.dumps({"status": "completed", "params": {"seed": SEED}}),
                                               "")
        raise AssertionError(f"unexpected zps-ai call: {args}")

    def sent(self) -> list[str]:
        return next(c for c in self.calls if c[:2] == ["call", "image"])


@pytest.fixture
def cli_fake(monkeypatch) -> FakeCli:
    fake = FakeCli()
    monkeypatch.setattr(zps_ai, "_spawn", fake)
    return fake


def _still(tmp_path: Path, name: str = "ref.png") -> Path:
    path = tmp_path / name
    Image.new("RGB", (40, 30), (0, 255, 0)).save(path)
    return path


def test_a_prompt_alone_is_one_send_job_and_its_png_is_published(cli_fake, tmp_path):
    result = gen.generate_image(PROVIDER_ZPS_AI, "-a green slime", tmp_path / "out.png")

    sent = cli_fake.sent()
    assert sent[:3] == ["call", "image", "/send"]
    assert "-a green slime" in cli_fake.prompts[0]
    assert not any(a.startswith(("width", "height", "images")) for a in sent)
    with Image.open(result.out) as image:
        assert image.format == "PNG" and image.size == (16, 12)
    extra = result.to_dict()["extra"]
    assert extra["auth_source"] == "zps-ai CLI" and extra["job_id"] == UID and extra["seed"] == SEED


def test_references_go_in_order_to_a_reference_job(cli_fake, tmp_path):
    refs = [_still(tmp_path, "a.png"), _still(tmp_path, "b.png")]
    gen.generate_image(PROVIDER_ZPS_AI, "the slime from image 1", tmp_path / "out.png", refs=refs)

    sent = cli_fake.sent()
    assert sent[:3] == ["call", "image", "/send-reference"]
    assert [a for a in sent if a.startswith("images[]@=")] == [f"images[]@={r.resolve()}" for r in refs]


@pytest.mark.parametrize("aspect_ratio, size", [
    ("16:9", (1360, 768)),
    ("9:16", (768, 1360)),
    ("1:1", (1024, 1024)),
])
def test_an_aspect_ratio_is_sent_as_a_size_in_sixteens(cli_fake, tmp_path, aspect_ratio, size):
    gen.generate_image(PROVIDER_ZPS_AI, "a slime", tmp_path / "out.png", aspect_ratio=aspect_ratio)

    sent = cli_fake.sent()
    assert f"width:={size[0]}" in sent and f"height:={size[1]}" in sent


@pytest.mark.parametrize("kwargs, said", [
    ({"quality": "high"}, "--quality"),
    ({"model": "flux"}, "--model"),
    ({"aspect_ratio": "wide"}, "--aspect-ratio"),
    ({"aspect_ratio": "1:20"}, "256"),
    ({"resolution": "2k"}, "--resolution"),
    ({"transparent": True, "alpha_mode": "native"}, "native"),
])
def test_what_the_service_cannot_take_is_refused_before_anything_is_sent(cli_fake, tmp_path, kwargs, said):
    with pytest.raises(SystemExit, match=said):
        gen.generate_image(PROVIDER_ZPS_AI, "a slime", tmp_path / "out.png", **kwargs)
    assert not any(c[:2] == ["call", "image"] for c in cli_fake.calls)


def test_a_job_this_run_stopped_waiting_for_is_named_with_how_to_download_it(cli_fake, tmp_path):
    cli_fake.wait_times_out = True

    with pytest.raises(GenTimeoutError, match=f"zps-ai jobs wait {UID} --download"):
        gen.generate_image(PROVIDER_ZPS_AI, "a slime", tmp_path / "out.png")
    assert not (tmp_path / "out.png").exists()


def test_a_finished_job_whose_download_cannot_be_read_is_named_not_timed_out(cli_fake, tmp_path):
    cli_fake.wait_lists_nothing = True

    with pytest.raises(SystemExit, match=f"zps-ai jobs wait {UID} --download") as stopped:
        gen.generate_image(PROVIDER_ZPS_AI, "a slime", tmp_path / "out.png")
    assert not isinstance(stopped.value, GenTimeoutError)
    assert "finished" in str(stopped.value)


def test_the_cli_gen_flag_takes_zps_ai(cli_fake, tmp_path, capsys):
    assert cli.main(["gen", "--provider", "zps-ai", "--prompt", "a slime", "--out", str(tmp_path / "o.png")]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provider"] == PROVIDER_ZPS_AI


def test_with_subscription_logins_off_no_zps_ai_cli_is_run(cli_fake, tmp_path, monkeypatch):
    monkeypatch.setenv("SPRITE_GEN_LOGINS", "off")

    with pytest.raises(SystemExit, match="SPRITE_GEN_LOGINS=off"):
        gen.generate_image(PROVIDER_ZPS_AI, "a slime", tmp_path / "out.png")
    assert cli_fake.calls == []
