# SPDX-License-Identifier: Apache-2.0
"""ZPS's AI portal pictures (`gen --provider zps-ai`), on the `zps-ai` CLI login and nothing else.

The login and the job are `zps-ai`'s (`zps_ai`): a prompt alone is an `image /send` job, with `--ref` an
`image /send-reference` job taking the references as image 1, image 2, ... in order. `--aspect-ratio` is sent as a
width and height in sixteens (`zps_ai.image_size`); the portal runs one model and sizes in pixels, not grok's tiers,
so `--model`, `--quality` and `--resolution` are refused.

Transparency is `chroma`: the picture is drawn on a key and keyed out (`chroma.key_transparent`), as for grok and
higgsfield, so a sprite passes sprite-gen's own keying and checks; a prompt for `--transparent` names the key
background, as for grok. The portal has no call that reads a picture back,
so the facing check and `logo`'s text check have nothing to ask (`vision`).
"""
from __future__ import annotations

from pathlib import Path

from . import zps_ai
from .base import (
    GEN_TIMEOUT_SECONDS,
    PROVIDER_ZPS_AI,
    TRANSPARENCY_CHROMA,
    GenRequest,
    GenTimeoutError,
    ProviderRun,
    publish_png,
)

WHO = "zps-ai-gen"
NO_VISION = ("zps-ai-gen: ZPS's AI portal makes pictures and has no vision call to read one back ({what}); "
             "use codex, grok or openai for it")


class ZpsAiProvider:
    name = PROVIDER_ZPS_AI
    transparency = TRANSPARENCY_CHROMA
    vision = False  # no call that reads a picture back: the facing check and logo's text check have none to ask

    def inspect_facing(self, path: Path, workdir: Path) -> tuple[str, dict]:
        raise SystemExit(NO_VISION.format(what="the facing check"))

    def inspect_image(self, path: Path, workdir: Path, prompt: str, *, label: str = "vision check") -> tuple[str, dict]:
        raise SystemExit(NO_VISION.format(what=label))

    def generate(self, request: GenRequest, workdir: Path) -> ProviderRun:
        if request.native_alpha:
            raise SystemExit(f"{WHO}: the zps-ai provider draws on a chroma key and keys it out; it asks for no "
                             "native alpha channel")
        for flag, value in (("--model", request.model), ("--quality", request.quality),
                            ("--resolution", request.resolution)):
            if value is not None:
                raise SystemExit(f"{WHO}: {flag} is not something ZPS's AI portal takes (one model, no quality, a "
                                 "size from --aspect-ratio); drop it or name another provider")
        size = zps_ai.image_size(request.aspect_ratio, who=WHO)
        work = workdir / "zps-ai"
        uid = zps_ai.submit_image(request.prompt, refs=list(request.refs), size=size, work=work, who=WHO)
        try:
            job = zps_ai.wait(uid, work=work, timeout=GEN_TIMEOUT_SECONDS, who=WHO)
        except zps_ai.JobUnfinished as stopped:
            fetch = f"`zps-ai jobs wait {uid} --download -o <folder>` downloads it"
            if stopped.made:
                raise SystemExit(f"{WHO}: zps-ai job {uid} {stopped.said}; the picture is made and billed: {fetch}") \
                    from None
            raise GenTimeoutError(f"{WHO}: zps-ai job {uid} {stopped.said}; it may still finish and is billed: "
                                  f"{fetch} (gen-timeout)") from None
        publish_png(job.data, request.raw, label=WHO)
        return ProviderRun(provider=self.name, elapsed_seconds=job.elapsed_seconds, model=None,
                           extra={"auth_source": zps_ai.AUTH_SOURCE, "job_id": uid, "seed": job.seed,
                                  "seed_unread": job.seed_unread,
                                  **({"width": size[0], "height": size[1]} if size else {})})
