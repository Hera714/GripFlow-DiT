"""Render the four synchronized case-113007 panels in the Chinese README.

Requires Python, NumPy and Pillow. Run from the repository root:
    python docs/make_gif.py
Use --font and --bold for another installed Chinese typeface.
The only image inputs are the demo's verified lossless frame sheets.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent / "demo"
START, END = 70, 192
SOURCE = 113007
BG, INK, NAVY, TEAL = "#f3f6f6", "#132f41", "#14334a", "#00685e"
MUTED, LINE, WHITE = "#446071", "#d6e3e4", "#ffffff"
PRED, TRUE = "#007668", "#b35418"
W, H = 760, 736
LEFT, TOP, SIDE, SPACE = 221, 133, 256, 3
FONTS = {}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_clips():
    source = (DEMO / "catalog.js").read_text(encoding="utf-8").strip()
    catalog = json.loads(source.split("=", 1)[1].rstrip(";"))
    record, = [item for item in catalog if item["seed"] == SOURCE]
    meta = json.loads((DEMO / "manifest.json").read_bytes())
    assert meta["step_hz"] == 20 and meta["seed"] == 17
    videos, heights = {}, {}
    for row in range(2):
        for col, label in enumerate(("pred", "true")):
            clip = record["clips"][col][row]
            url = clip["url"]
            assert url == f"assets/{SOURCE}-{label}-{row}.webp"
            proof = meta["sha256"][url]
            raw = (DEMO / url).read_bytes()
            assert digest(raw) == proof["webp"]
            with Image.open(BytesIO(raw)) as sheet:
                tiles = np.asarray(sheet.convert("RGB")).reshape(14, 128, 14, 128, 3)
                frames = tiles.transpose(0, 2, 1, 3, 4).reshape(196, 128, 128, 3)[:193]
            assert digest(frames.tobytes()) == proof["rgb"]
            videos[row, col] = frames
            heights[row, col] = clip["z"]
            assert len(clip["z"]) == 193
    assert all(np.array_equal(v[0], videos[0, 0][0]) for v in videos.values())
    return videos, heights


def typeface(override, bold):
    families = (
        ("msyhbd.ttc", "NotoSansCJK-Bold.ttc", "PingFang.ttc") if bold else
        ("msyh.ttc", "NotoSansCJK-Regular.ttc", "PingFang.ttc")
    )
    for name in ([override] if override else families):
        try:
            return ImageFont.truetype(name, 18)
        except OSError:
            continue
    raise OSError("Chinese typeface not found. Supply --font and --bold.")


def label(draw, x, y, text, size, fill=INK, bold=False, anchor="lm"):
    key = (bold, size)
    if key not in FONTS:
        FONTS[key] = FONTS[bold].font_variant(size=size)
    draw.text((x, y), text, fill=fill, font=FONTS[key], anchor=anchor)


def points(heights, row, col):
    top = TOP + row * (SIDE + SPACE) + 160
    return [(40 + round((i - START) * 160 / (END - START)),
             top + round((680 - heights[row, col][i]) * 63 / 230))
            for i in range(START, END + 1)]


def background(heights):
    image = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(image)
    label(d, 22, 23, "GripFlow-DiT", 17, TEAL, True)
    label(d, 738, 24, "起点 113007    /    采样种子 17    /    原始 20 Hz    /    GIF 10 帧每秒", 15, MUTED, anchor="rm")
    label(d, 21, 61, "回撤方向变了，第二次还能抓住蓝罐吗？", 27, INK, True)
    d.rounded_rectangle((21, 92, 736, TOP - 1), radius=10, fill=NAVY)
    d.rectangle((21, 109, 736, TOP - 1), fill=NAVY)
    label(d, 40, 112, "动作条件", 17, WHITE, True)
    for col, title in enumerate(("模型生成", "仿真真值")):
        x = LEFT + SIDE // 2 + col * (SIDE + SPACE)
        d.ellipse((x - 58, 108, x - 49, 117), fill=("#48d5be", "#ffb678")[col])
        label(d, x + 10, 112, title, 18, WHITE, True, "mm")
    for row, title in enumerate(("原动作", "回撤 +Y")):
        top = TOP + row * (SIDE + SPACE)
        shade = (NAVY, TEAL)[row]
        d.rectangle((21, top, LEFT - 1, top + SIDE - 1), fill=WHITE)
        d.rectangle((21, top, 25, top + SIDE - 1), fill=shade)
        d.rounded_rectangle((40, top + 18, 69, top + 47), radius=7, fill=shade)
        label(d, 55, top + 32, "AB"[row], 18, WHITE, True, "mm")
        label(d, 80, top + 31, title, 22, shade, True)
        label(d, 40, top + 74, "蓝罐中心高度", 15, MUTED)
        label(d, 201, top + 74, "mm", 14, MUTED, anchor="rm")
        for col, name in enumerate(("预测", "真值")):
            cy = top + 105 + 30 * col
            color = (PRED, TRUE)[col]
            d.line((40, cy, 55, cy), fill=color, width=3)
            label(d, 64, cy, name, 16, color)
        d.rounded_rectangle((36, top + 157, 204, top + 227), radius=6, fill=BG)
        for col in (1, 0):
            d.line(points(heights, row, col), fill=(PRED, TRUE)[col],
                   width=(2, 4)[col], joint="curve")
    d.rounded_rectangle((21, 651, 736, 715), radius=10, fill=WHITE)
    label(d, 40, 683, "同步回放", 16, INK, True)
    label(d, 147, 683, "3.50 s", 15, MUTED, anchor="mm")
    label(d, 570, 683, "9.60 s", 15, MUTED, anchor="mm")
    d.rounded_rectangle((187, 680, 529, 686), radius=3, fill=LINE)
    return image


def render(plate, videos, heights, i):
    image = plate.copy()
    d = ImageDraw.Draw(image)
    for row in range(2):
        top = TOP + row * (SIDE + SPACE)
        for col in range(2):
            x = LEFT + (SIDE + SPACE) * col
            frame = Image.fromarray(videos[row, col][i])
            image.paste(frame.resize((SIDE, SIDE), Image.Resampling.NEAREST), (x, top))
            label(d, 200, top + 104 + 30 * col, str(heights[row, col][i]),
                  23, (PRED, TRUE)[col], True, "rm")
        px, py = points(heights, row, 0)[i - START]
        d.line((px, top + 157, px, top + 227), fill=MUTED, width=1)
        d.ellipse((px - 4, py - 4, px + 4, py + 4), fill=PRED, outline=WHITE)
    progress = 187 + round((i - START) * 342 / (END - START))
    d.line((187, 683, progress, 683), fill=TEAL, width=6)
    d.ellipse((progress - 7, 676, progress + 7, 690), fill=TEAL)
    label(d, 716, 682, f"{i / 20:.2f} s", 22, TEAL, True, "rm")
    return image


def encode(videos, heights, plate, stride):
    # One palette and no spatial dithering avoid frame-dependent quantization noise.
    # Oversample chromatic source pixels so the dark blue can and yellow band
    # retain their colors despite being much smaller than the desk and robot.
    samples = Image.new("RGB", (W, H * 6))
    accents = []
    for j, step in enumerate((70, 100, 127, 146, 181)):
        samples.paste(render(plate, videos, heights, step), (0, j * H))
        for v in videos.values():
            pixels = v[step].reshape(-1, 3)
            r, g, b = pixels.astype(np.int16).T
            accents.append(pixels[(b - r > 12) | ((r - b > 38) & (g - b > 17))])
    samples.paste(Image.fromarray(np.resize(np.concatenate(accents), (H, W, 3))), (0, 5 * H))
    colors = [ImageColor.getrgb(c) for c in (
        BG, INK, NAVY, TEAL, MUTED, LINE, WHITE, PRED, TRUE, "#48d5be", "#ffb678")]
    n = 256 - len(colors)
    palette = samples.quantize(colors=n, method=Image.Quantize.MEDIANCUT)
    palette.putpalette(palette.getpalette()[:n * 3] + [v for c in colors for v in c])
    frames, durations = [], []
    for step in range(START, END + 1, stride):
        frame = render(plate, videos, heights, step).quantize(
            palette=palette, dither=Image.Dither.NONE)
        frames.append(frame)
        durations.append(750 if step in (146, END) else 50 * stride)
    output = BytesIO()
    frames[0].save(output, format="GIF", append_images=frames[1:], save_all=True,
                   loop=0, duration=durations, disposal=1, optimize=False,
                   palette=palette.getpalette())
    return output.getvalue(), durations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font")
    parser.add_argument("--bold")
    args = parser.parse_args()
    FONTS[False] = typeface(args.font, False)
    FONTS[True] = typeface(args.bold, True)
    videos, heights = load_clips()
    plate = background(heights)
    stride = 2
    raw, durations = encode(videos, heights, plate, stride)
    if len(raw) >= 8_000_000:
        raise ValueError("GIF is larger than 8 MB")
    with Image.open(BytesIO(raw)) as gif:
        assert gif.n_frames == len(durations) and gif.info["loop"] == 0
        for frame, duration in enumerate(durations):
            gif.seek(frame)
            assert gif.info["duration"] == duration
            step = START + frame * stride
            expected = render(plate, videos, heights, step)
            error = np.abs(np.asarray(gif.convert("RGB"), dtype=np.int16) - np.asarray(expected))
            assert error.mean() < 4
    (HERE / "grasp.gif").write_bytes(raw)
    print("frames", len(durations), "stride", stride, "milliseconds", sum(durations),
          "bytes", len(raw), "sha256", digest(raw))


if __name__ == "__main__":
    main()
