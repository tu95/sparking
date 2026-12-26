#!/usr/bin/env python3
"""make_art.py: render full-width 1:1 GitHub-column Retina English and Chinese charts for sparking README.

Designed at 920px logical width (S=2 -> 1840px Retina, SS=4 -> 3680px supersampled) so every chart
fits GitHub's README column at full width. Requires Python 3.10+ and macOS Menlo and Heiti fonts.

  uv run --offline --with pillow python3 tools/make_art.py assets/numbers.json assets/
  uv run --offline --with pillow python3 tools/make_art.py assets/numbers.json assets/zh/ --zh
"""
import argparse, json, math, os
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Menlo.ttc"
ZH = False
S = 2   # Output Retina scale (1840px wide for 920px logical width)
SS = 4  # Supersampling scale for anti-aliased vector curves
LW = 920
W = LW * S

BG = (5, 5, 7)
CARD_BG = (11, 12, 16)
GRID = (34, 38, 48)
FRAME = (58, 62, 74)
WHITE = (248, 250, 252)
LIGHT = (214, 219, 228)
GRAY = (154, 160, 172)
GOLD = (245, 158, 11)
EMERALD = (34, 197, 94)
CYAN = (56, 189, 248)


def tr(en, zh):
    return zh if ZH else en


def fm(size, bold=False, scale=S, text=""):
    # Heiti SC is face 1 in both bundled macOS collections. Keep Menlo for numbers.
    if any("\u3400" <= c <= "\u9fff" for c in text):
        weight = "Medium" if bold else "Light"
        return ImageFont.truetype(f"/System/Library/Fonts/STHeiti {weight}.ttc",
                                  int(round((size + 1) * scale)), index=1)
    return ImageFont.truetype(FONT, int(round(size * scale)), index=1 if bold else 0)


def center(d, y, text, font, fill, width, **kwargs):
    w = d.textlength(text, font=font)
    d.text(((width - w) / 2, y), text, font=font, fill=fill, **kwargs)


def rtext(d, x_right, y, text, font, fill):
    w = d.textlength(text, font=font)
    d.text((x_right - w, y), text, font=font, fill=fill)


def draw_bolt(d, cx, cy, h, color=GOLD):
    pts = [
        (cx + 0.14 * h, cy - 0.50 * h),
        (cx - 0.34 * h, cy + 0.06 * h),
        (cx - 0.02 * h, cy + 0.06 * h),
        (cx - 0.14 * h, cy + 0.50 * h),
        (cx + 0.34 * h, cy - 0.06 * h),
        (cx + 0.02 * h, cy - 0.06 * h),
    ]
    d.polygon(pts, fill=color)


def fit(text, width, size, bold=False, k=SS):
    """Fit to a measured column, preserving a consistent size for short labels."""
    f = fm(size, bold, k, text)
    while f.getlength(text) > width and size > 3:
        size -= 1 / k
        f = fm(size, bold, k, text)
    return f


def axis_limit(values, intervals=6, room=1.08):
    high = max(values) * room
    order = 10 ** math.floor(math.log10(max(1, high / intervals)))
    step = next(v * order for v in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)
                if v * order >= high / intervals)
    return math.ceil(high / step) * step, step


def panel(height, title, subtitle):
    k = SS
    w, h = LW * k, height * k
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    m = 14 * k
    d.rounded_rectangle([m, m, w - m, h - m], radius=10 * k, fill=CARD_BG, outline=FRAME, width=2 * k)
    draw_bolt(d, 38 * k, 46 * k, 26 * k)
    d.text((58 * k, 31 * k), title, font=fit(title, w - 92 * k, 19, True), fill=WHITE)
    d.text((58 * k, 62 * k), subtitle, font=fit(subtitle, w - 92 * k, 13.5), fill=GRAY)
    return im, d


def render_banner(nums, out):
    bw = 1040 * S
    bh = 380 * S
    im = Image.new("RGB", (bw, bh), (0, 0, 0))
    d = ImageDraw.Draw(im)
    m = 18 * S
    brand = "sparking"
    face = fm(66, True)
    left = (bw - d.textlength(brand, font=face) - 60 * S) / 2
    draw_bolt(d, left + 20 * S, 70 * S, 61 * S)
    d.text((left + 60 * S, 24 * S), brand, font=face, fill=WHITE)
    y = 104 * S
    center(d, y + 12 * S, nums["subtitle"], fit(nums["subtitle"], bw - 80 * S, 14, k=S), LIGHT, bw)
    stats = nums["stats"]
    n = len(stats)
    colw = (bw - 2 * 44 * S) / n
    ys = y + 50 * S
    for i, (big, small) in enumerate(stats):
        cx = 44 * S + colw * (i + 0.5)
        bf = fit(big, colw - 18 * S, 32, True, S)
        sf = fit(small, colw - 16 * S, 14, k=S)
        tw = d.textlength(big, font=bf)
        d.text((cx - tw / 2, ys), big, font=bf, fill=WHITE)
        sw = d.textlength(small, font=sf)
        d.text((cx - sw / 2, ys + 46 * S), small, font=sf, fill=GRAY)
        if i:
            x = 44 * S + colw * i
            d.line([x, ys, x, ys + 66 * S], fill=FRAME, width=2 * S)
    bottom = ys + 66 * S + 26 * S
    im = im.crop((0, 0, bw, bottom + m))
    d = ImageDraw.Draw(im)
    d.rectangle([m, m, bw - m, bottom], outline=FRAME, width=2 * S)
    im.save(out)


def render_decode_peak(cfg, out):
    k = SS
    rows = cfg["rows"]
    lh = 38
    H_log = 102 + lh * len(rows) + 54
    im, d = panel(H_log, cfg["title"], cfg["sub"])
    w, h = im.size

    vmax = max(r[1] for r in rows)
    bx0 = 216 * k
    bx1 = 484 * k
    y = 104 * k
    cmap = {"gold": GOLD, "emerald": EMERALD, "cyan": CYAN,
            "violet": (192, 132, 252), "rose": (251, 113, 133)}

    for lab, v, detail, cname in rows:
        bcol = cmap.get(cname, GOLD)
        d.text((34 * k, y + 3 * k), lab, font=fit(lab, bx0 - 44 * k, 14, True), fill=WHITE)
        bh = 21 * k
        d.rounded_rectangle([bx0, y + 2 * k, bx1, y + 2 * k + bh], radius=4 * k, fill=(22, 25, 34))
        bw = max(10 * k, int((bx1 - bx0) * (v / vmax)))
        d.rounded_rectangle([bx0, y + 2 * k, bx0 + bw, y + 2 * k + bh], radius=4 * k, fill=bcol)
        v_str = f"{v:,.1f}"
        rtext(d, bx1 + 78 * k, y + 2 * k, v_str, fm(14.5, True, k), bcol)
        d.text((bx1 + 92 * k, y + 4 * k), detail, font=fit(detail, w - bx1 - 125 * k, 13.5), fill=LIGHT)
        y += lh * k

    d.text((34 * k, h - 44 * k), cfg["note"], font=fit(cfg["note"], w - 68 * k, 12.5), fill=GRAY)
    im.resize((W, H_log * S), Image.Resampling.LANCZOS).save(out)


def render_decode_scaling(cfg, out):
    """One row per workload. Keep every value aligned to its concurrency column."""
    k = SS
    levels = cfg["concurrencies"]
    series = cfg["series"]
    left, right = 30, LW - 30
    first, top, head_h, row_h = 228, 87, 46, 60
    col = (right - first) / len(levels)
    end = top + head_h + row_h * len(series)
    height = end + 58
    im = Image.new("RGB", (LW * k, height * k), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((10*k, 10*k, (LW-10)*k, (height-10)*k),
                        radius=14*k, fill=CARD_BG, outline=FRAME, width=k)

    def label(x, y, text, size, color, bold=False, align="left"):
        face = fm(size, bold, k, text)
        x0, y0, x1, y1 = d.textbbox((0, 0), text, font=face)
        dx = {"left": x0, "center": (x0+x1)/2, "right": x1}[align]
        d.text((x*k-dx, y*k-(y0+y1)/2), text, font=face, fill=color)

    def band(x0, y0, x1, y1, fill):
        d.rectangle((x0*k, y0*k, x1*k, y1*k), fill=fill)

    draw_bolt(d, 48*k, 48*k, 30*k)
    label(72, 48, tr("Decode throughput", "并发解码速度"), 24, WHITE, True)
    label(right-10, 48, tr("Aggregate tok/s", "总吞吐量  ·  tok/s"), 16, GOLD, True, "right")
    band(left, top, right, top+head_h, (29, 33, 42))
    label(left+18, top+head_h/2, tr("Workload", "测试场景"), 15, LIGHT, True)
    for j, c in enumerate(levels):
        x = first + (j+1)*col - 20
        if j == len(levels)-1:
            band(first+j*col, top, right, top+head_h, (61, 43, 19))
        header = tr(f"{c} stream" if c == 1 else f"{c} streams", f"{c} 路")
        label(x, top+head_h/2, header, 14.5, GOLD if j == len(levels)-1 else LIGHT, True, "right")

    for i, row in enumerate(series):
        y = top + head_h + i*row_h
        mid = y + row_h/2
        band(left, y, right, y+row_h, (19, 22, 29) if i%2 else (15, 17, 23))
        band(right-col, y, right, y+row_h, (40, 32, 23) if i%2 else (34, 27, 20))
        band(left, y+row_h-0.6, right, y+row_h, (39, 42, 51))
        color = tuple(row["color"])
        d.rounded_rectangle(((left+13)*k, (mid-15)*k, (left+17)*k, (mid+15)*k),
                            radius=2*k, fill=color)
        label(left+30, mid-9, tr(row["name"], row["name_zh"]), 17, WHITE, True)
        label(left+30, mid+12, tr(row["task"], row["task_zh"]), 12, GRAY)
        for j, (_, rate) in enumerate(zip(levels, row["vals"], strict=True)):
            last = j == len(levels)-1
            label(first+(j+1)*col-20, mid, f"{rate:,.1f}", 20,
                  (255, 189, 83) if last else WHITE, last, "right")

    label(left+10, end+22, tr("256 tokens per stream  ·  Temperature 0",
                            "每路生成 256 个 token  ·  温度 0"), 12, GRAY)
    label(right-10, end+22, cfg["version"] + "  ·  " + cfg["date"], 12, GRAY, False, "right")
    im.resize((W, height*S), Image.Resampling.LANCZOS).save(out)


def render_prefill_1m(cfg, out):
    k = SS
    labels = cfg["labels"]
    e2e = cfg["e2e_tps"]
    ttft = cfg["ttft_s"]
    tokens = cfg["tokens"]
    im, d = panel(480, tr("Cold prefill throughput and time to first token", "冷启动预填充吞吐量与首字延迟"),
                  tr(cfg.get("sub", "Uncached prompt tokens / time to first token  ·  No fixed overhead subtracted"),
                     cfg.get("sub_zh", "未命中缓存的输入 token 数 ÷ 首字耗时  ·  保留全部固定开销")))
    px0, py0, px1, py1 = 135 * k, 122 * k, 852 * k, 382 * k
    spread = max(max(e2e) - min(e2e), max(e2e) * 0.15)
    _, step = axis_limit([spread], 5)
    ymin = max(0, math.floor(min(e2e) / step - 1.2) * step)
    ymax = math.ceil(max(e2e) / step + 0.9) * step

    def y_of(v):
        return py1 - (py1 - py0) * ((v - ymin) / (ymax - ymin))

    for i in range(round((ymax - ymin) / step) + 1):
        yv = ymin + i * step
        yy = y_of(yv)
        d.line([px0, yy, px1, yy], fill=GRID if i else FRAME, width=k)
        rtext(d, px0 - 42 * k, yy - 8 * k, f"{yv:,.0f}", fm(12, False, k), GRAY)
    axis = tr("Tokens/s", "吞吐量（tok/s）")
    d.text((38 * k, py0 - 29 * k), axis, font=fm(11, True, k, axis), fill=GOLD)

    spacing = (px1 - px0) / (len(labels) - 1)
    pts = []
    for i, (lb, ts, rate) in enumerate(zip(labels, ttft, e2e, strict=True)):
        x = px0 + spacing * i
        pts.append((x, y_of(rate)))
        d.line([x, py0, x, py1], fill=GRID, width=k)
        center(d, py1 + 10 * k, lb, fit(lb, spacing - k, 13, True), WHITE, x * 2)
        t_str = f"{ts * 1000:.0f} ms" if ts < 1.0 else f"{ts:.2f} s"
        center(d, py1 + 30 * k, t_str, fit(t_str, spacing - k, 12), CYAN, x * 2)

    d.line(pts, fill=GOLD, width=5 * k, joint="curve")
    for i, ((x, y), rate) in enumerate(zip(pts, e2e)):
        r = 6 * k
        d.ellipse([x - r, y - r, x + r, y + r], fill=GOLD, outline=BG, width=2 * k)
        txt = f"{rate:,.1f}"
        font = fit(txt, spacing - 5 * k, 13, True)
        # Label the low side of a steep segment below the line where possible.
        neighbors = pts[max(i - 1, 0):i + 2]
        steep = any(y - other_y > 38 * k for _, other_y in neighbors)
        top = y + 11 * k if steep and y + 32 * k < py1 else y - 29 * k
        d.text((x - font.getlength(txt) / 2, top), txt, font=font, fill=WHITE,
               stroke_width=2 * k, stroke_fill=CARD_BG)
    note = tr(f"Bottom row (cyan) shows cold TTFT  ·  {labels[-1]} test used {tokens[-1]:,} prompt tokens.",
              f"下方青色数字表示首字延迟  ·  {labels[-1]} 档实际输入 {tokens[-1]:,} 个 token")
    center(d, 440 * k, note, fit(note, 844 * k, 12), GRAY, im.width)
    im.resize((W, 480 * S), Image.Resampling.LANCZOS).save(out)


def render_claude_pd(cfg, out):
    k = SS
    im, d = panel(480, tr("Messages API  ·  Four-turn agent simulation", "Messages API  ·  四轮智能体模拟测试"),
                  tr(cfg.get("sub", "/v1/messages  ·  Four turns per agent  ·  Turn 1 is excluded from warm TTFT"),
                     cfg.get("sub_zh", "/v1/messages  ·  每个智能体对话四轮  ·  热启动首字延迟只统计第 2 至 4 轮")))
    levels = cfg["levels"]
    if ZH:
        levels = cfg.get("levels_zh", [s.replace("x Agents", " 路").replace("x Agent", " 路") for s in levels])
    cold, warm, gen = cfg["first_p50_ms"], cfg["followup_p50_ms"], cfg["gen_tps"]
    baseline = (106, 115, 133)
    top, bottom = 145 * k, 388 * k

    def grid(x0, values, title, color):
        d.text((x0, 99 * k), title, font=fit(title, 362 * k, 13, True), fill=color)
        limit, step = axis_limit(values, 5, 1.13)
        def y(v):
            return bottom - (bottom - top) * v / limit
        for i in range(round(limit / step) + 1):
            yy = y(i * step)
            d.line([x0, yy, x0 + 360 * k, yy], fill=GRID if i else FRAME, width=k)
            rtext(d, x0 - 8 * k, yy - 7 * k, f"{i * step:,.0f}", fm(11.5, False, k), GRAY)
        return y

    left, right = 80 * k, 516 * k
    latency = grid(left, cold + warm, tr("Median TTFT (ms)  ·  Lower is better", "首字延迟中位数（ms）  ·  越低越好"), GOLD)
    rate = grid(right, gen, tr("Generated tokens/s  ·  Higher is better", "生成吞吐量（tok/s）  ·  越高越好"), EMERALD)
    group = 360 * k / len(levels)
    for i, (label, v0, v1, speed) in enumerate(zip(levels, cold, warm, gen, strict=True)):
        mid = group * (i + 0.5)
        for off, val, color, text_color in ((-0.21, v0, baseline, LIGHT), (0.21, v1, GOLD, GOLD)):
            x = left + mid + off * group
            y = latency(val)
            half = 0.17 * group
            d.rounded_rectangle([x - half, y, x + half, bottom], radius=4 * k, fill=color)
            txt = f"{val:,.1f}"
            center(d, y - 22 * k, txt, fit(txt, group * 0.4, 12, True), text_color, x * 2,
                   stroke_width=2 * k, stroke_fill=CARD_BG)

        x, y = right + mid, rate(speed)
        d.rounded_rectangle([x - group / 4, y, x + group / 4, bottom], radius=5 * k, fill=EMERALD)
        txt = f"{speed:,.1f}"
        center(d, y - 23 * k, txt, fit(txt, group - 2 * k, 14, True), EMERALD, x * 2,
               stroke_width=2 * k, stroke_fill=CARD_BG)
        for x0 in (left, right):
            center(d, bottom + 11 * k, label, fit(label, group - 3 * k, 12, True), WHITE, (x0 + mid) * 2)

    ver = cfg.get("version", "v0.4.0")
    for x, color, label in (
        (80, baseline, tr("Turn 1", "首轮")),
        (264, GOLD, tr("Turns 2–4", "第 2 至 4 轮")),
        (516, EMERALD, tr(f"{ver} Auto  ·  Generation only", f"{ver} 自动调度  ·  仅计生成 token")),
    ):
        d.rectangle([x * k, 438 * k, (x + 12) * k, 450 * k], fill=color)
        d.text(((x + 19) * k, 436 * k), label, font=fm(12, False, k, label), fill=LIGHT)
    im.resize((W, 480 * S), Image.Resampling.LANCZOS).save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render sparking README charts")
    parser.add_argument("numbers", type=argparse.FileType("r", encoding="utf-8"))
    parser.add_argument("output")
    parser.add_argument("--zh", action="store_true", help="Use Simplified Chinese labels")
    args = parser.parse_args()
    ZH = args.zh
    with args.numbers as f:
        nums = json.load(f)
    od = args.output
    os.makedirs(od, exist_ok=True)
    banner = nums["banner"]
    peak = nums["decode_peak"]
    if ZH:
        banner = {**banner, **nums.get("banner_zh", {})}
        peak = {**peak, **nums.get("decode_peak_zh", {})}
        if [r[1] for r in peak["rows"]] != [r[1] for r in nums["decode_peak"]["rows"]]:
            raise ValueError("English and Chinese decode charts must use the same results")
    render_banner(banner, os.path.join(od, "banner.png"))
    render_decode_peak(peak, os.path.join(od, peak["file"]))
    render_decode_scaling(nums["decode_scaling"], os.path.join(od, "chart-decode-scaling.png"))
    render_prefill_1m(nums["prefill_1m"], os.path.join(od, "chart-prefill-1m.png"))
    render_claude_pd(nums["claude_pd"], os.path.join(od, "chart-claude-pd.png"))
    print("ok: generated all 5 sparking charts in", od)
