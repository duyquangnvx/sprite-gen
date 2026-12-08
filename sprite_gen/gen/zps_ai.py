# SPDX-License-Identifier: Apache-2.0
"""ZPS's AI portal through its `zps-ai` CLI: MiniMax-H3 first/last-frame clips (`video /send-fl`) for `video --provider zps-ai`.

The CLI is the user's own login (`zps-ai login`, or `ZPS_AI_TOKEN` it reads itself): sprite-gen reads no token and
calls no portal URL. A clip is two calls, so a run cut short can come back to its job without buying it again:
`zps-ai call video /send-fl ... --json` queues the job and answers its uid, then `zps-ai jobs wait <uid> --download`
waits for it and downloads the mp4. `video-resume --provider zps-ai --request-id <uid>` runs the second call alone.

The prompt goes in the format the model was trained on (`zps-ai guide video`, "FL"): the line aligning the pictures
with the clip's timeline, then `integrated_multimodal_description`, `overall_soundscape` and `non_diegetic_music`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import refusal
from .base import provider_binary, provider_subprocess_env

BINARY = "zps-ai"
INSTALL = ("install the zps-ai CLI and sign in (`zps-ai login`; check with `zps-ai doctor`): "
           "https://zps-ai-console.zingplay.com/cli/install.sh")
# What the service takes (`zps-ai docs video /send-fl`, read 2026-12-08): whole seconds 1..15, default 5; the short
# side 768 (the model's own, sent as nothing), 576 or 480.
DURATION_MIN, DURATION_MAX, DURATION_DEFAULT = 1, 15, 5
RESOLUTION_DEFAULT = "720p"
SHORT_SIDE = {RESOLUTION_DEFAULT: None, "480p": 480}
SUBMIT_TIMEOUT_SECONDS = 360  # above the CLI's own 300 s wait for an answer, so its error comes first
SHOW_TIMEOUT_SECONDS = 60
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


def submit(prompt: str, *, first: Path | None, last: Path | None, duration: int, short_side: int | None,
           work: Path, who: str) -> str:
    """Queue one FL job and answer its uid."""
    if first is None and last is None:
        raise ValueError("zps_ai.submit needs a first or a last frame")
    pictures: Pictures = "first-last" if first and last else "first" if first else "last"
    work.mkdir(parents=True, exist_ok=True)
    prompt_file = work / "prompt.txt"
    prompt_file.write_text(fl_prompt(prompt, pictures=pictures, duration=duration), encoding="utf-8")
    args = ["call", "video", "/send-fl"]
    if first is not None:
        args.append(f"first_frame@={first}")
    if last is not None:
        args.append(f"last_frame@={last}")
    args += [f"duration:={duration}", f"prompt=@{prompt_file}"]
    if short_side is not None:
        args.append(f"resolution:={short_side}")
    try:
        done = _cli([*args, "--json"], timeout=SUBMIT_TIMEOUT_SECONDS, who=who)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{who}: zps-ai did not answer within {SUBMIT_TIMEOUT_SECONDS} s, so a job may be queued and "
                         "billed: find its uid in `zps-ai jobs` and run `sprite-gen video-resume --provider zps-ai "
                         "--request-id <uid> --out ...` instead of sending it again") from None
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
