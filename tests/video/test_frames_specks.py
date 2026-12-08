import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from sprite_gen.video import frames

SIZE = 128
FRAMES = 6
BODY = (24, 28, 96, 124)
SPARK = (110, 6, 118, 14)  # 64 px: under a hundredth of the body, far from it
OPAQUE = 128  # the codec softens a small spark's colour; kept, it stays well over half opaque


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """A body on the green key with a small yellow spark drawn apart from it, as a sticker's sparkle lines are."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required")
    made = tmp_path_factory.mktemp("clip")
    for k in range(FRAMES):
        im = Image.new("RGB", (SIZE, SIZE), (0, 255, 0))
        im.paste((200, 60, 90), BODY)
        im.paste((250, 200, 20), SPARK)
        im.save(made / f"frame-{k:04}.png")
    subprocess.run(["ffmpeg", "-v", "error", "-framerate", "24", "-i", str(made / "frame-%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "0", str(made / "clip.mp4")], check=True)
    return made / "clip.mp4"


def key(clip, out, *extra):
    assert frames.main(["--clip", str(clip), "--out-dir", str(out), "--key", "green", *extra]) == 0
    return json.loads((out / "frames.report.json").read_text())


def spark_alpha(out):
    inner = (SPARK[0] + 2, SPARK[1] + 2, SPARK[2] - 2, SPARK[3] - 2)
    return [int(np.asarray(Image.open(p))[inner[1]:inner[3], inner[0]:inner[2], 3].min())
            for p in sorted((out / "keyed").glob("*.png"))]


def test_default_drops_a_small_piece_apart_from_the_body(clip, tmp_path):
    report = key(clip, tmp_path / "out")
    assert report["specks"]["mode"] == "drop"
    assert report["specks"]["dropped"] == FRAMES
    assert set(spark_alpha(tmp_path / "out")) == {0}


def test_keep_leaves_every_piece_apart_from_the_body(clip, tmp_path):
    report = key(clip, tmp_path / "out", "--specks", "keep")
    assert report["specks"]["mode"] == "keep"
    assert report["specks"]["dropped"] == 0
    assert min(spark_alpha(tmp_path / "out")) >= OPAQUE


def test_unknown_specks_mode_is_refused(clip, tmp_path):
    with pytest.raises(SystemExit):
        frames.main(["--clip", str(clip), "--out-dir", str(tmp_path / "out"), "--specks", "maybe"])
