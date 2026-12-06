import json
import math

import numpy as np
import pytest
from PIL import Image

from sprite_gen.video import loop

SIZE = 96
PERIOD = 12
SPARK = (70, 8, 74, 12)  # 16 px: under a hundredth of the body, apart from it


def sticker_frames(tmp_path):
    """A bobbing body with a small spark drawn apart from it in every frame, as a sticker's sparkle lines are."""
    directory = tmp_path / "keyed"
    directory.mkdir()
    for k in range(4 * PERIOD):
        im = Image.new("RGBA", (SIZE, SIZE))
        bob = round(3 * math.sin(2 * math.pi * k / PERIOD))
        im.paste((240, 200, 60, 255), (24, 30 + bob, 64, 90 + bob))
        im.paste((250, 220, 40, 255), SPARK)
        im.save(directory / f"frame-{k:03d}.png")
    return directory


def cut(frames, out, *extra):
    args = ["--frames-dir", str(frames), "--out-dir", str(out), "--state", "idle", "--cycle", "fixed",
            "--start", "0", "--length", str(PERIOD), "--fill-held", "off", "--seam-max", "10", *extra]
    assert loop.main(args) == 0
    return json.loads((out / "loop.loop.report.json").read_text())


def spark_alpha(out):
    return [int(np.asarray(Image.open(p))[SPARK[1]:SPARK[3], SPARK[0]:SPARK[2], 3].min())
            for p in sorted((out / "cycle").glob("*.png"))]


def test_default_drops_a_small_piece_apart_from_the_body(tmp_path):
    report = cut(sticker_frames(tmp_path), tmp_path / "out")
    assert report["specks_dropped"] == PERIOD
    assert report["cut_args"]["specks"] == "drop"
    assert set(spark_alpha(tmp_path / "out")) == {0}


def test_keep_leaves_every_piece_apart_from_the_body(tmp_path):
    report = cut(sticker_frames(tmp_path), tmp_path / "out", "--specks", "keep")
    assert report["specks_dropped"] == 0
    assert report["cut_args"]["specks"] == "keep"
    assert set(spark_alpha(tmp_path / "out")) == {255}


def test_unknown_specks_mode_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        loop.main(["--frames-dir", str(sticker_frames(tmp_path)), "--out-dir", str(tmp_path / "out"),
                   "--specks", "maybe"])
