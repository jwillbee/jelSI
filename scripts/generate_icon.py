"""Generate cohesive flagship jelLM application icons (.png, multi-size .ico) matching favicon.svg."""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"


def generate_icons() -> tuple[Path, Path]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    size = 512
    pad = 20
    radius = 118

    # Base diagonal indigo -> royal blue -> luminous cyan gradient
    grad = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = grad.load()
    span = float(size - 2 * pad)
    for y in range(pad, size - pad):
        ty = (y - pad) / span
        for x in range(pad, size - pad):
            tx = (x - pad) / span
            t = 0.55 * tx + 0.45 * ty
            if t < 0.5:
                k = t * 2.0
                r = int(17 + (59 - 17) * k)
                g = int(24 + (130 - 24) * k)
                b = int(68 + (246 - 68) * k)
            else:
                k = (t - 0.5) * 2.0
                r = int(59 + (6 - 59) * k)
                g = int(130 + (182 - 130) * k)
                b = int(246 + (212 - 246) * k)
            px[x, y] = (r, g, b, 255)

    # Squircle mask
    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([pad, pad, size - pad, size - pad], radius=radius, fill=255)
    grad.putalpha(mask)

    # Soft radial ambient glow in upper-right
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.ellipse([230, -30, 560, 290], fill=(34, 211, 238, 105))
    gdraw.ellipse([-60, 260, 270, 560], fill=(99, 102, 241, 115))
    glow = glow.filter(ImageFilter.GaussianBlur(58))
    glow.putalpha(Image.composite(glow.getchannel("A"), Image.new("L", (size, size), 0), mask))
    img = Image.alpha_composite(grad, glow)

    # Subtle inner specular rim & neural orbital ring
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.rounded_rectangle(
        [pad + 4, pad + 4, size - pad - 4, size - pad - 4],
        radius=radius - 4,
        outline=(255, 255, 255, 65),
        width=5,
    )
    odraw.ellipse([68, 68, size - 68, size - 68], outline=(255, 255, 255, 52), width=6)

    # Three precision synaptic nodes on the orbital ring
    cx_c, cy_c, r_orb = 256.0, 256.0, 188.0
    for deg in (-52, 68, 188):
        rad = math.radians(deg)
        nx = cx_c + r_orb * math.cos(rad)
        ny = cy_c + r_orb * math.sin(rad)
        odraw.ellipse([nx - 16, ny - 16, nx + 16, ny + 16], fill=(34, 211, 238, 110))
        odraw.ellipse([nx - 9, ny - 9, nx + 9, ny + 9], fill=(255, 255, 255, 235))

    img = Image.alpha_composite(img, overlay)

    # Crisp geometric 'jel' monogram with subtle drop shadow
    font = None
    for font_name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(font_name, 204)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    text = "jel"
    txt_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(txt_layer)
    bbox = tdraw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (size - tw) // 2 - bbox[0]
    ty = (size - th) // 2 - bbox[1] - 12

    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.text((tx, ty + 8), text, fill=(7, 11, 26, 150), font=font)
    shadow = shadow.filter(ImageFilter.GaussianBlur(10))
    img = Image.alpha_composite(img, shadow)

    tdraw.text((tx, ty), text, fill=(255, 255, 255, 255), font=font)
    img = Image.alpha_composite(img, txt_layer)

    png_path = ASSETS_DIR / "jellm.png"
    ico_path = ASSETS_DIR / "jellm.ico"
    img.save(png_path, format="PNG")
    img.save(ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"Generated cohesive jelLM icons: {png_path}, {ico_path}")
    return png_path, ico_path


if __name__ == "__main__":
    generate_icons()
