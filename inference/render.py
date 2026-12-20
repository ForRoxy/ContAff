# SPDX-License-Identifier: MIT
"""Colored point clouds and registered orthographic previews."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CONTACT = ("#e1e5ec", "#fdd072", "#f47739", "#c1253c", "#68082b")
CHANGE = ("#17479d", "#52a1dc", "#e6e8ed", "#f77850", "#ab1535")
INK = "#222637"
LABELS = {"contact": "Contact", "raw_a": "A  /  frozen", "raw_b": "B  /  frozen",
          "adapted_a": "A  /  adapted", "adapted_b": "B  /  adapted",
          "raw_delta": "A - B  /  frozen", "delta": "A - B  /  adapted"}


def colors(values, signed, limit):
    stops = CHANGE if signed else CONTACT
    palette = np.array([list(bytes.fromhex(s[1:])) for s in stops])
    knots = np.linspace(-limit if signed else 0, limit, len(stops))
    return np.stack([np.interp(values, knots, channel) for channel in palette.T],
                    axis=1).round().astype(np.uint8)


def write_ply(path, points, rgb, values):
    with path.open("x", encoding="ascii") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(f"element vertex {len(points)}\n")
        for axis in "xyz":
            stream.write(f"property double {axis}\n")
        for channel in ("red", "green", "blue"):
            stream.write(f"property uchar {channel}\n")
        stream.write("property float score\nend_header\n")
        np.savetxt(stream, np.column_stack((points, rgb, values)),
                   fmt="%.17g %.17g %.17g %d %d %d %.9g")


def save_predictions(folder, points, maps):
    pair = "delta" in maps
    # Shared symmetric range makes the two difference fields directly comparable.
    limit = 1.0
    if pair:
        limit = max(0.001, float(np.abs(maps["raw_delta"]).max()), float(np.abs(maps["delta"]).max()))
    rows = (("raw_a", "raw_b", "raw_delta"), ("adapted_a", "adapted_b", "delta")) if pair else (("contact",),)
    xyz = np.asarray(points, dtype=np.float64)
    xyz = xyz - (xyz.max(0) + xyz.min(0)) / 2
    xyz *= 251 / np.ptp(xyz, axis=0).max()
    canvas = Image.new("RGB", (1050, 142 + 342 * len(rows)), "#f4f5f8")
    draw = ImageDraw.Draw(canvas)
    title, label, small = [ImageFont.load_default(size=n) for n in (30, 20, 16)]
    draw.text((28, 20), "ContAff  /  Interaction response" if pair else "ContAff  /  Contact prediction",
              font=title, fill=INK)
    for signed in range(2 if pair else 1):
        x = 545 if signed else 28
        scale = limit if signed else 1.0
        caption = ("Signed change: blue = stronger B, red = stronger A"
                   if signed else "Contact score")
        draw.text((x, 65), caption, font=small, fill=INK)
        gradient = colors(np.linspace(-scale if signed else 0, scale, 320), signed, scale)
        canvas.paste(Image.fromarray(gradient[None]).resize((320, 12)), (x + 65, 96))
        draw.text((x, 91), f"-{scale:.3f}" if signed else "0", fill=INK, font=small)
        draw.text((x + 396, 91), f"+{scale:.3f}" if signed else "1", fill=INK, font=small)
        if signed:
            draw.text((x + 221, 111), "0", font=small, fill=INK)
    painted = {}
    for name, values in maps.items():
        rgb = colors(values, name.endswith("delta"), limit if name.endswith("delta") else 1.0)
        np.save(folder / (name + ".npy"), values, allow_pickle=False)
        write_ply(folder / (name + ".ply"), points, rgb, values)
        painted[name] = [tuple(map(int, c)) for c in rgb]
    for row, names in enumerate(rows):
        for col in range(3):
            name = names[col] if pair else "contact"
            i, j, depth = (0, 1, 2) if pair else ((0, 1, 2), (0, 2, 1), (1, 2, 0))[col]
            x, y = 18 + col * 343, 134 + row * 342
            draw.rounded_rectangle((x, y, x + 328, y + 325), radius=14, fill="white")
            axes = "XYZ"[i] + "XYZ"[j]
            draw.text((x + 20, y + 14), LABELS[name], font=label, fill=INK)
            draw.text((x + 278, y + 16), axes, font=small, fill="#565e70")
            for index in np.argsort(xyz[:, depth], kind="stable"):
                u, v = x + 164 + xyz[index, i], y + 178 - xyz[index, j]
                draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill=painted[name][index])
    canvas.save(folder / "preview.png")
