# SPDX-License-Identifier: Apache-2.0
"""ZPS's AI portal through its `zps-ai` CLI: MiniMax-H3 first/last-frame clips (`video /send-fl`) for
`video --provider zps-ai`, and pictures (`image /send`, `/send-reference`) for `gen --provider zps-ai`.

The CLI is the user's own login (`zps-ai login`, or `ZPS_AI_TOKEN` it reads itself): sprite-gen reads no token and
calls no portal URL. A job is two calls, so a run cut short can come back to its job without buying it again:
`zps-ai call <service> <path> ... --json` queues the job and answers its uid, then `zps-ai jobs wait <uid> --download`
waits for it and downloads the result. `video-resume --provider zps-ai --request-id <uid>` runs the second call alone.

The prompt goes in the format the model was trained on (`zps-ai guide video`, "FL"): the line aligning the pictures
with the clip's timeline, then `integrated_multimodal_description`, `overall_soundscape` and `non_diegetic_music`.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from . import refusal
from .base import LOGINS_OFF, logins_on, provider_binary, provider_subprocess_env

BINARY = "zps-ai"
AUTH_SOURCE = "zps-ai CLI"
INSTALL = ("install the zps-ai CLI and sign in (`zps-ai login`; check with `zps-ai doctor`): "
           "https://zps-ai-console.zingplay.com/cli/install.sh")
# What the service takes (`zps-ai docs video /send-fl`, read 2026-12-08): whole seconds 1..15, default 5; the short
# side 768 (the model's own, sent as nothing), 576 or 480.
DURATION_MIN, DURATION_MAX, DURATION_DEFAULT = 1, 15, 5
RESOLUTION_DEFAULT = "720p"
SHORT_SIDE = {RESOLUTION_DEFAULT: None, "480p": 480}
SUBMIT_TIMEOUT_SECONDS = 360  # above the CLI's own 300 s wait for an answer, so its error comes first
SHOW_TIMEOUT_SECONDS = 60
# A picture's size (`zps-ai guide image`): each side 256..4096 and a multiple of 16. The tiers of `--resolution` are
# the side of a square, as on grok (1.5k is 1408 px at 1:1).
IMAGE_SIDE = {"1k": 1024, "1.5k": 1408, "2k": 2048}
IMAGE_SIDE_DEFAULT = "1k"
IMAGE_SIZE_STEP = 16
IMAGE_SIDE_MIN, IMAGE_SIDE_MAX = 256, 4096
FAILED = frozenset({"error", "cancelled"})

Pictures = Literal["first", "last", "first-last"]


@dataclass(frozen=True)
class Job:
    uid: str
    data: bytes
    seed: int | None
    seed_unread: str | None
    elapsed_seconds: float


@dataclass(frozen=True)
class Shown:
    status: str
    error: str | None
    seed: int | None


class JobUnfinished(Exception):
    """The job is queued (and may be billed) and this run stopped waiting for it: `video-resume` downloads it."""

    def __init__(self, uid: str, said: str, *, made: bool, elapsed_seconds: float) -> None:
        super().__init__(said)
        self.uid = uid
        self.said = said
        self.made = made
        self.elapsed_seconds = elapsed_seconds


def _spawn(argv: list[str], *, env: dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
    """The one place the binary runs."""
    return subprocess.run(argv, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout)


def _cli(args: list[str], *, timeout: float, who: str) -> subprocess.CompletedProcess[str]:
    if not logins_on():
        raise SystemExit(f"{who}: {LOGINS_OFF}, and zps-ai runs on its CLI login only; `zps-ai` is not run")
    try:
        return _spawn([provider_binary(BINARY), *args], env=provider_subprocess_env(), timeout=timeout)
    except FileNotFoundError:
        raise SystemExit(f"{who}: --provider zps-ai needs the `zps-ai` CLI on PATH; {INSTALL}") from None


def _said(done: subprocess.CompletedProcess[str]) -> str:
    text = (done.stderr or done.stdout or "").strip().replace("\n", " ")
    return refusal.redact(text)[:400] or f"exit {done.returncode} and nothing said"


def fl_prompt(prompt: str, *, pictures: Pictures, duration: int) -> str:
    """`prompt` in the FL format: the aligning line for the pictures given, the clip's description, no sound."""
    end = f"{duration:.2f}"
    if pictures == "first-last":
        anchor = ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
                  f"0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the {end}-second mark "
                  "of the target video.")
        pictures = "It starts on <Picture 1> and ends on exactly <Picture 2>."
    elif pictures == "last":
        anchor = ("How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with "
                  f"the {end}-second mark of the target video.")
        pictures = "It ends on exactly <Picture 1>."
    else:
        anchor = ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully "
                  "referenced.")
        pictures = "It starts on <Picture 1>, keeping its subject, design and framing."
    return (f"{anchor}\n\nintegrated_multimodal_description: [Shot 1] {prompt.strip()} {pictures}\n\n"
            "overall_soundscape: N/A\n\nnon_diegetic_music: N/A\n")


def _queue(service: str, path: str, items: list[str], *, prompt: str, work: Path, then: str, who: str) -> str:
    """Queue one job of `service` at `path` with `items` and `prompt` (sent from a file, so a prompt that starts with
    `-` stays a value), and answer its uid. `then` says what to do with a job that may be queued unnamed."""
    work.mkdir(parents=True, exist_ok=True)
    prompt_file = work / "prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8")
    try:
        done = _cli(["call", service, path, *items, f"prompt=@{prompt_file}", "--json"],
                    timeout=SUBMIT_TIMEOUT_SECONDS, who=who)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{who}: zps-ai did not answer within {SUBMIT_TIMEOUT_SECONDS} s, so a job may be queued and "
                         f"billed: find its uid in `zps-ai jobs` and {then} instead of sending it again") from None
    if done.returncode != 0:
        raise SystemExit(f"{who}: zps-ai refused the clip: {_said(done)}")
    try:
        uid = json.loads(done.stdout)["uid"]
    except (ValueError, KeyError, TypeError):
        raise SystemExit(f"{who}: zps-ai queued something but named no job uid; its answer: {done.stdout[:300]!r} "
                         "(see `zps-ai jobs`)") from None
    if not isinstance(uid, str) or not uid:
        raise SystemExit(f"{who}: zps-ai answered a job uid that is not one: {uid!r} (see `zps-ai jobs`)")
    return uid


def submit_clip(prompt: str, *, first: Path | None, last: Path | None, duration: int, short_side: int | None,
                work: Path, who: str) -> str:
    """Queue one FL clip job and answer its uid."""
    if first is None and last is None:
        raise ValueError("zps_ai.submit_clip needs a first or a last frame")
    pictures: Pictures = "first-last" if first and last else "first" if first else "last"
    items = [*([f"first_frame@={first}"] if first is not None else []),
             *([f"last_frame@={last}"] if last is not None else []),
             f"duration:={duration}",
             *([f"resolution:={short_side}"] if short_side is not None else [])]
    return _queue("video", "/send-fl", items, prompt=fl_prompt(prompt, pictures=pictures, duration=duration),
                  work=work, then="run `sprite-gen video-resume --provider zps-ai --request-id <uid> --out ...`",
                  who=who)


def image_size(aspect_ratio: str | None, resolution: str | None, *, first_ref: Path | None,
               who: str) -> tuple[int, int] | None:
    """The width and height a picture is asked for, or None for the service's own (1024 square, or image 1's ratio
    with references). A ratio not given with a resolution is image 1's, or square without one."""
    if aspect_ratio is None and resolution is None:
        return None
    if aspect_ratio is not None:
        ratio = _ratio(aspect_ratio, who=who)
    elif first_ref is not None:
        with Image.open(first_ref) as image:
            ratio = image.width / image.height
    else:
        ratio = 1.0
    side = IMAGE_SIDE[resolution or IMAGE_SIDE_DEFAULT]
    size = (_sixteens(side * math.sqrt(ratio)), _sixteens(side / math.sqrt(ratio)))
    if not all(IMAGE_SIDE_MIN <= length <= IMAGE_SIDE_MAX for length in size):
        raise SystemExit(f"{who}: --aspect-ratio {aspect_ratio} at {resolution or IMAGE_SIDE_DEFAULT} asks for "
                         f"{size[0]}x{size[1]}; zps-ai takes {IMAGE_SIDE_MIN}..{IMAGE_SIDE_MAX} px a side")
    return size


def _ratio(aspect_ratio: str, *, who: str) -> float:
    width, _, height = aspect_ratio.partition(":")
    if not (width.isdigit() and height.isdigit() and int(width) > 0 and int(height) > 0):
        raise SystemExit(f"{who}: --aspect-ratio must be W:H in whole numbers, e.g. 16:9, not {aspect_ratio!r}")
    return int(width) / int(height)


def _sixteens(length: float) -> int:
    return round(length / IMAGE_SIZE_STEP) * IMAGE_SIZE_STEP


def submit_image(prompt: str, *, refs: list[Path], size: tuple[int, int] | None, work: Path, who: str) -> str:
    """Queue one picture job, a reference job when `refs` are given (image 1, image 2, ... in order), and answer
    its uid."""
    items = [f"images[]@={ref}" for ref in refs]
    if size is not None:
        items += [f"width:={size[0]}", f"height:={size[1]}"]
    return _queue("image", "/send-reference" if refs else "/send", items, prompt=prompt, work=work,
                  then="download it with `zps-ai jobs wait <uid> --download`", who=who)


def _show(uid: str, *, who: str) -> Shown | str:
    """The job as `zps-ai jobs show` reads it, or why it could not be read."""
    try:
        done = _cli(["jobs", "show", uid, "--json"], timeout=SHOW_TIMEOUT_SECONDS, who=who)
    except subprocess.TimeoutExpired:
        return f"`zps-ai jobs show` did not answer within {SHOW_TIMEOUT_SECONDS} s"
    if done.returncode != 0:
        return f"`zps-ai jobs show` failed: {_said(done)}"
    try:
        shown = json.loads(done.stdout)
    except ValueError:
        return "`zps-ai jobs show` answered no JSON"
    if not isinstance(shown, dict) or not isinstance(shown.get("status"), str):
        return "`zps-ai jobs show` answered no status"
    params = shown.get("params")
    seed = params.get("seed") if isinstance(params, dict) else None
    error = shown.get("error")
    return Shown(status=shown["status"], error=refusal.redact(str(error)) if error else None,
                 seed=seed if isinstance(seed, int) and not isinstance(seed, bool) else None)


def wait(uid: str, *, work: Path, timeout: float, who: str) -> Job:
    """Wait for job `uid` and download its clip. A job the portal says failed ends the run with its error; one this
    run stops waiting for, for any other reason, is JobUnfinished."""
    started = time.monotonic()
    folder = work / "download"
    if folder.exists():
        shutil.rmtree(folder)
    try:
        done = _cli(["jobs", "wait", uid, "--download", "-o", str(folder), "--json"], timeout=timeout, who=who)
    except subprocess.TimeoutExpired:
        raise JobUnfinished(uid, f"was still running after {timeout:.0f} s", made=False,
                            elapsed_seconds=time.monotonic() - started) from None
    shown = _show(uid, who=who)
    if done.returncode != 0:
        if isinstance(shown, Shown) and shown.status in FAILED:
            raise SystemExit(f"{who}: zps-ai job {uid} {shown.status}: {shown.error or _said(done)}")
        said = f"could not be waited for ({_said(done)})" + (f"; {shown}" if isinstance(shown, str) else "")
        raise JobUnfinished(uid, said, made=isinstance(shown, Shown) and shown.status == "completed",
                            elapsed_seconds=time.monotonic() - started)
    try:
        files = json.loads(done.stdout)
        clip = Path(files[0]["path"])
        data = clip.read_bytes()
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        raise JobUnfinished(uid, f"finished, but its download could not be read ({exc})", made=True,
                            elapsed_seconds=time.monotonic() - started) from None
    return Job(uid=uid, data=data, seed=shown.seed if isinstance(shown, Shown) else None,
               seed_unread=shown if isinstance(shown, str) else None, elapsed_seconds=time.monotonic() - started)
