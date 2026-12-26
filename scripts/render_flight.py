"""Draw the two end views from recorded positions in the offline 4.9K replay."""

import json
import re
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / "research/results49k/index.html").read_text(encoding="utf-8")
data = json.loads(re.search(r'<script id="experiment" type="application/json">(.*?)</script>', source)[1])
case = data["cases"][0]
depth, half_y, half_z = case["aperture"]
radius, hz = data["radius"], data["hz"]
width, height, res = 1160, 532, 2
ink, pale, teal, orange = "#F1FAFB", "#AAC4CB", "#5CE4C1", "#FF8C6B"


@lru_cache(None)
def font(size, bold=False):
    names = ("msyhbd.ttc", "NotoSansCJK-Bold.ttc") if bold else ("msyh.ttc", "NotoSansCJK-Regular.ttc")
    for name in names:
        try:
            return ImageFont.truetype(name, size * res)
        except OSError:
            pass
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK for the figure")


def frame(tick):
    im = Image.new("RGB", (width * res, height * res), "#0B202D")
    d = ImageDraw.Draw(im)

    def point(x, y):
        return (round(x * res), round(y * res))

    def line(coords, color, w=1):
        d.line([point(*p) for p in coords], fill=color, width=round(w * res))

    def text(x, y, s, size, color=ink, bold=False, anchor="lm"):
        d.text(point(x, y), s, fill=color, font=font(size, bold), anchor=anchor)

    def box(x, y, w, h, fill=None, edge=None, stroke=1, rounded=0):
        d.rounded_rectangle([point(x, y), point(x+w, y+h)], rounded*res,
                            fill, edge, round(stroke*res))

    text(32, 42, "AeroNav", 29, teal, True)
    line([(191, 28), (191, 56)], "#47606D", 1.5)
    text(211, 42, "同一动作，两种结局", 27, bold=True)
    text(1128, 42, "等待 400 ms    /    目标前速 3.05 m/s", 20, pale, anchor="rm")

    for side, track in enumerate(["paths", "alternate"]):
        base = 26 + 564 * side
        path = case[track][case["initial"]]
        samples = [v for v in path["samples"] if v[0] <= tick]
        t, x, y, z, cy, cz, _ = samples[-1]
        passed = x > depth + radius
        hit = path["status"] == 2 and t == path["duration"]
        color = orange if hit else teal if passed else "#FFC866"
        state = "碰撞" if hit else "穿过第二门" if passed else "穿越中" if x >= -radius else "接近中"
        box(base, 82, 544, 374, "#102E3E", "#294C5A", 1, 11)
        text(base+20, 113, "改变门的后续运动" if side else "原始门轨迹", 21, bold=True)
        text(base+524, 113, state, 21, color, True, "rm")
        scale = 84
        ox, oy = base + 235, 262
        for i in range(-4, 7):
            a = ox + scale * 0.5 * i
            line([(a, 151), (a, 431)], "#1E4050")
        for i in range(-2, 4):
            a = oy + scale * 0.5 * i
            line([(base+20, a), (base+524, a)], "#1E4050")
        mx, my = ox + cy * scale, oy - cz * scale
        u, v = ox + y * scale, oy - z * scale
        w, h = half_y * scale, half_z * scale
        gate = orange if hit else "#5AD4E0"
        box(mx-w, my-h, 2*w, 2*h, "#0B2330", gate, 2)
        for sx in (-1, 1):
            for sy in (-1, 1):
                a, b = mx + sx*w, my + sy*h
                line([(a-14*sx,b),(a,b),(a,b-14*sy)],gate,5)
        line([(ox+p[4]*scale,oy-p[5]*scale) for p in samples], "#407788", 2)
        line([(mx-6,my),(mx+6,my)],gate,1.5)
        line([(mx,my-6),(mx,my+6)],gate,1.5)
        line([(ox+p[2]*scale,oy-p[3]*scale) for p in samples], "#E8BF72", 2)
        r = radius * scale
        d.ellipse([point(u-r,v-r),point(u+r,v+r)], outline=color, width=4)
        box(u-7,v-4,14,9,color,rounded=3)
        for s in (-1, 1):
            line([(u+s*4, v+1), (u+s*12, v-4)], color, 3)
            line([(u+s*7,v-7),(u+s*16,v-7)],color,2)
        text(base+20, 427, f"+{t/hz:.2f} s", 18, pale)
        line([(base+136,427),(base+520,427)],"#355564",4)
        line([(base+136,427),(base+136+384*t/hz,427)],color,4)

    text(32, 494, "第二门正视投影    /    布局 53000121", 18, pale)
    text(1128, 494, "方框为门洞，圆圈为机体碰撞范围", 18, pale, anchor="rm")
    return im.resize((width,height), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    # Hold the last frame so the outcome remains legible between loops.
    frames = [frame(t) for t in [*range(0,140,10),138,*range(140,201,10)]]
    output = ROOT / "docs/flight.gif"
    output.parent.mkdir(exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], loop=0,
                   duration=[850]+[160]*13+[300]+[160]*6+[2200], optimize=True)
