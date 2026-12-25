"""Talking Bad app art: adaptive icon layers (Google TV's round app tiles), a flat icon and the TV banner.
Periodic-table boxes Ta (73) and Ba (56) on a smoky green background.
Run: uv run --with pillow python tools/make_logo.py   (writes into android/assistant/res)
Preview: android/assistant/build/logo-preview.png. Needs the Noto Sans fonts (fonts-noto-core)."""
import math
import random
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

APP = Path(__file__).resolve().parents[1] / "android/assistant"
RES = APP / "res"
PREVIEW = APP / "build/logo-preview.png"
BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
S = 4  # draw at 4x, then downscale for smooth edges

DEEP = (2, 8, 5)
GLOW = (20, 74, 36)
SMOKE = (96, 160, 104)


def background(w, h, cx=.5, cy=.45, hexes=True):
    """Deep green with a soft glow, drifting smoke and a faint hexagon lattice."""
    img = Image.new("RGB", (w, h), DEEP)
    glow = Image.new("RGB", (w, h), (0, 0, 0))
    r = max(w, h) * .5
    ImageDraw.Draw(glow).ellipse((w * cx - r, h * cy - r, w * cx + r, h * cy + r), fill=GLOW)
    img = Image.blend(img, glow.filter(ImageFilter.GaussianBlur(r * .5)), .95)
    rnd = random.Random(11)
    for scale, alpha in ((20, .34), (8, .16)):  # two octaves of smoke
        n = Image.new("L", (max(2, w // scale), max(2, h // scale)))
        n.putdata([rnd.randint(0, 255) for _ in range(n.width * n.height)])
        n = n.resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(w / 60))
        img = Image.composite(Image.new("RGB", (w, h), SMOKE), img, n.point(lambda v, a=alpha: int(max(0, v - 96) * a * 1.9)))
    if hexes:
        lat = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(lat)
        side = min(w, h) / 7
        dx, dy = side * math.sqrt(3), side * 1.5
        for row in range(-1, int(h / dy) + 2):
            for col in range(-1, int(w / dx) + 2):
                x0 = col * dx + (dx / 2 if row % 2 else 0)
                y0 = row * dy
                pts = [(x0 + side * math.cos(math.radians(60 * k + 30)), y0 + side * math.sin(math.radians(60 * k + 30)))
                       for k in range(7)]
                d.line(pts, fill=255, width=max(1, int(min(w, h) / 220)))
        fade = Image.new("L", (w, h), 0)  # lattice only near the glow, fading out
        ImageDraw.Draw(fade).ellipse((w * cx - r * .8, h * cy - r * .8, w * cx + r * .8, h * cy + r * .8), fill=255)
        fade = fade.filter(ImageFilter.GaussianBlur(r * .3))
        lat = ImageChops.multiply(lat, fade).point(lambda v: v * 30 // 255)
        img = Image.composite(Image.new("RGB", (w, h), (160, 220, 165)), img, lat)
    vig = Image.new("L", (w, h), 0)  # vignette
    ImageDraw.Draw(vig).ellipse((-w * .08, -h * .08, w * 1.08, h * 1.08), fill=255)
    vig = vig.filter(ImageFilter.GaussianBlur(min(w, h) * .22))
    return Image.composite(img, Image.new("RGB", (w, h), (1, 6, 3)), vig)


def box(size, symbol, number, mass):
    """One element box, RGBA, with a glossy top and a thin light rim."""
    b = Image.new("RGBA", (size, size))
    d = ImageDraw.Draw(b)
    for i in range(size):  # diagonal-ish gradient: bright top-left, deep bottom-right
        t = i / size
        d.line((0, i, size, i), fill=(int(84 - 52 * t), int(168 - 82 * t), int(82 - 50 * t), 255))
    shade = Image.new("L", (size, size))
    ImageDraw.Draw(shade).polygon([(size, 0), (size, size), (0, size)], fill=70)
    b = Image.composite(Image.new("RGBA", (size, size), (8, 30, 12, 255)), b, shade.filter(ImageFilter.GaussianBlur(size * .3)))
    gloss = Image.new("L", (size, size))
    ImageDraw.Draw(gloss).ellipse((-size * .4, -size * .95, size * 1.4, size * .42), fill=46)
    b = Image.composite(Image.new("RGBA", (size, size), (255, 255, 255, 255)), b, gloss.filter(ImageFilter.GaussianBlur(size * .04)))
    d = ImageDraw.Draw(b)
    rim = max(2, size // 36)
    d.rectangle((0, 0, size - 1, size - 1), outline=(176, 226, 172, 255), width=rim)
    d.rectangle((rim, rim, size - 1 - rim, size - 1 - rim), outline=(20, 60, 26, 255), width=max(1, rim // 2))
    d.text((size * .09, size * .06), str(number), font=ImageFont.truetype(REG, int(size * .16)), fill=(240, 250, 240, 255))
    f = ImageFont.truetype(BOLD, int(size * .54))
    d.text((size * .5 + size * .02, size * .54 + size * .025), symbol, font=f, fill=(6, 30, 10, 150), anchor="mm")
    d.text((size * .5, size * .54), symbol, font=f, fill=(255, 255, 255, 255), anchor="mm")
    d.text((size * .5, size * .885), mass, font=ImageFont.truetype(REG, int(size * .115)), fill=(222, 240, 222, 255),
           anchor="mm")
    return b


def place(layer, b, x, y):
    """Paste a box with a soft drop shadow."""
    size = b.width
    sh = Image.new("L", layer.size, 0)
    ImageDraw.Draw(sh).rectangle((x + size * .05, y + size * .09, x + size * 1.05, y + size * 1.09), fill=170)
    sh = sh.filter(ImageFilter.GaussianBlur(size * .07))
    shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    shadow.putalpha(sh)
    layer.alpha_composite(shadow)
    layer.alpha_composite(b, (int(x), int(y)))


def icon_layers():
    """108 dp adaptive icon at xxxhdpi (432 px). Content stays inside the 66 dp safe circle."""
    n = 432 * S
    c = n / 2
    bg = background(n, n, .5, .5)
    fg = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    s = int(114 * S)  # farthest corner 139 px from the centre: inside the visible 144 px circle
    place(fg, box(s, "Ta", 73, "180.95"), c - 118 * S, c - 74 * S)
    place(fg, box(s, "Ba", 56, "137.33"), c + 4 * S, c - 40 * S)
    return bg.resize((432, 432), Image.LANCZOS), fg.resize((432, 432), Image.LANCZOS)


def flat_icon(bg, fg):
    """192 px icon for places that do not use adaptive icons: the layers, zoomed to the visible 72 dp."""
    full = bg.convert("RGBA")
    full.alpha_composite(fg)
    crop = 432 * 18 // 108  # adaptive icons show the middle 72 of 108 dp
    full = full.crop((crop, crop, 432 - crop, 432 - crop)).resize((192, 192), Image.LANCZOS)
    mask = Image.new("L", (192 * S, 192 * S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, 192 * S - 1, 192 * S - 1), radius=40 * S, fill=255)
    full.putalpha(mask.resize((192, 192), Image.LANCZOS))
    return full


def word(img, x, y, size, symbol, number, mass, rest):
    place(img, box(size, symbol, number, mass), x, y)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(BOLD, int(size * .64))
    tx, ty = x + size * 1.05, y + size * .8
    d.text((tx + size * .035, ty + size * .035), rest, font=f, fill=(0, 0, 0, 200), anchor="ls")
    d.text((tx, ty), rest, font=f, fill=(244, 248, 240, 255), anchor="ls")
    return tx + d.textlength(rest, font=f)


def banner():
    """320x180 TV banner: "Ta lking" over "Ba d", centred."""
    w, h = 320 * S, 180 * S
    img = background(w, h, .5, .5).convert("RGBA")
    size = 66 * S
    probe = ImageDraw.Draw(img)
    f = ImageFont.truetype(BOLD, int(size * .64))
    top_w = size * 1.05 + probe.textlength("lking", font=f)
    shift = size * .9  # second line starts under "lking", as on the title card
    left = (w - max(top_w, shift + size * 1.05 + probe.textlength("d", font=f))) / 2
    word(img, left, 14 * S, size, "Ta", 73, "180.95", "lking")
    word(img, left + shift, 96 * S, size, "Ba", 56, "137.33", "d")
    return img.convert("RGB").resize((320, 180), Image.LANCZOS)


def preview(bg, fg, flat, ban):
    """The round tile as Google TV crops it, at tile size and large, beside the banner and flat icon."""
    out = Image.new("RGB", (1240, 460), (18, 18, 20))
    full = bg.convert("RGBA")
    full.alpha_composite(fg)
    for size, x in ((300, 30), (150, 360)):
        k = full.resize((int(size * 108 / 72),) * 2, Image.LANCZOS)
        o = (k.width - size) // 2
        k = k.crop((o, o, o + size, o + size))
        m = Image.new("L", (size * 4, size * 4), 0)
        ImageDraw.Draw(m).ellipse((0, 0, size * 4 - 1, size * 4 - 1), fill=255)
        out.paste(k, (x, 80), m.resize((size, size), Image.LANCZOS))
    out.paste(flat, (339, 250), flat)
    out.paste(ban.resize((640, 360), Image.LANCZOS), (570, 50))
    return out


def main():
    bg, fg = icon_layers()
    flat = flat_icon(bg, fg)
    ban = banner()
    (RES / "drawable-xxxhdpi").mkdir(parents=True, exist_ok=True)
    (RES / "drawable-anydpi-v26").mkdir(parents=True, exist_ok=True)
    bg.save(RES / "drawable-xxxhdpi/icon_bg.png")
    fg.save(RES / "drawable-xxxhdpi/icon_fg.png")
    (RES / "drawable-anydpi-v26/icon.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">\n'
        '    <background android:drawable="@drawable/icon_bg" />\n'
        '    <foreground android:drawable="@drawable/icon_fg" />\n'
        '</adaptive-icon>\n')
    flat.save(RES / "drawable-xhdpi/icon.png")
    ban.save(RES / "drawable-xhdpi/banner.png")
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    preview(bg, fg, flat, ban).save(PREVIEW)
    print("wrote", RES, "and", PREVIEW)


if __name__ == "__main__":
    main()
