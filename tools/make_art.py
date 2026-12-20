#!/usr/bin/env python3
"""make_art.py: render full-width 1:1 GitHub-column Retina English charts for sparking README.

Designed at 920px logical width (S=2 -> 1840px Retina, SS=4 -> 3680px supersampled) so every chart
displays at 100% width in GitHub's ~880px README column with zero downscaling blur or tiny text.

  uv run --offline --with pillow --with pyfiglet python3 tools/make_art.py assets/numbers.json assets/
"""
import json, math, os, sys
from PIL import Image, ImageDraw, ImageFont
import pyfiglet

FONT = "/System/Library/Fonts/Menlo.ttc"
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
DIM = (112, 118, 130)
GOLD = (245, 158, 11)
GOLD_SOFT = (180, 114, 8)
EMERALD = (34, 197, 94)
CYAN = (56, 189, 248)


def fm(size, bold=False, scale=S):
    return ImageFont.truetype(FONT, int(round(size * scale)), index=1 if bold else 0)


def center(d, y, text, font, fill, width):
    w = d.textlength(text, font=font)
    d.text(((width - w) / 2, y), text, font=font, fill=fill)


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


def draw_dashed_line(d, x0, y0, x1, y1, fill, width, dash=12, gap=8):
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist <= 0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        d.line([x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end], fill=fill, width=width)
        pos += dash + gap


def render_banner(nums, out):
    bw = 1040 * S
    bh = 380 * S
    im = Image.new("RGB", (bw, bh), (0, 0, 0))
    d = ImageDraw.Draw(im)
    m = 18 * S
    center(d, 30 * S, "~/sparking  ·  switchless 4x nvidia dgx spark", fm(13), GRAY, bw)
    art = pyfiglet.figlet_format("SPARKING", font="ansi_shadow", width=400).rstrip("\n").split("\n")
    art = [l for l in art if l.strip()]
    af = fm(15)
    lh = 17 * S
    aw = max(d.textlength(l, font=af) for l in art)
    bolt_h = len(art) * lh * 0.86
    gap = 24 * S
    total_w = bolt_h * 0.72 + gap + aw
    x_start = (bw - total_w) / 2
    y = 60 * S
    draw_bolt(d, x_start + bolt_h * 0.36, y + (len(art) * lh) / 2 - 3 * S, bolt_h)
    tx = x_start + bolt_h * 0.72 + gap
    for l in art:
        d.text((tx, y), l, font=af, fill=WHITE)
        y += lh
    center(d, y + 12 * S, nums["subtitle"], fm(13.5), LIGHT, bw)
    stats = nums["stats"]
    n = len(stats)
    colw = (bw - 2 * 44 * S) / n
    ys = y + 50 * S
    for i, (big, small) in enumerate(stats):
        cx = 44 * S + colw * (i + 0.5)
        bf = fm(32, True)
        sf = fm(11.5)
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
    H_log = 128 + lh * len(rows) + 46
    w, h = LW * k, H_log * k
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    m = 14 * k
    d.rounded_rectangle([m, m, w - m, h - m], radius=10 * k, fill=CARD_BG, outline=FRAME, width=2 * k)

    draw_bolt(d, 38 * k, 46 * k, 26 * k)
    d.text((58 * k, 31 * k), cfg["title"], font=fm(18.5, True, k), fill=WHITE)
    d.text((58 * k, 62 * k), cfg["sub"], font=fm(11, False, k), fill=GRAY)

    vmax = max(r[1] for r in rows)
    bx0 = 216 * k
    bx1 = 484 * k
    y = 104 * k
    cmap = {"gold": GOLD, "emerald": EMERALD, "cyan": CYAN}

    for lab, v, detail, cname in rows:
        bcol = cmap.get(cname, GOLD)
        d.text((34 * k, y + 3 * k), lab, font=fm(13.5, True, k), fill=WHITE)
        bh = 21 * k
        d.rounded_rectangle([bx0, y + 2 * k, bx1, y + 2 * k + bh], radius=4 * k, fill=(22, 25, 34))
        bw = max(10 * k, int((bx1 - bx0) * (v / vmax)))
        d.rounded_rectangle([bx0, y + 2 * k, bx0 + bw, y + 2 * k + bh], radius=4 * k, fill=bcol)
        v_str = f"{v:,.1f}"
        rtext(d, bx1 + 78 * k, y + 2 * k, v_str, fm(14.5, True, k), bcol)
        d.text((bx1 + 92 * k, y + 4 * k), detail, font=fm(11, False, k), fill=LIGHT)
        y += lh * k

    d.text((34 * k, h - 38 * k), cfg["note"], font=fm(10.5, False, k), fill=DIM)
    im.resize((W, H_log * S), Image.Resampling.LANCZOS).save(out)


def render_decode_scaling(cfg, out):
    k = SS
    H_log = 500
    w, h = LW * k, H_log * k
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    m = 14 * k
    d.rounded_rectangle([m, m, w - m, h - m], radius=10 * k, fill=CARD_BG, outline=FRAME, width=2 * k)

    draw_bolt(d, 38 * k, 46 * k, 26 * k)
    d.text((58 * k, 31 * k), "Multi-Concurrency Decode Scaling (1x -> 16x Aggregate tok/s)", font=fm(18, True, k), fill=WHITE)
    d.text((58 * k, 62 * k), "16 x 1M Full-Context Slots Resident  ·  WIDE=128 Tensor-Core Batching  ·  0 MiB Swap", font=fm(11, False, k), fill=GRAY)

    px0, py0, px1, py1 = 88 * k, 118 * k, 668 * k, 422 * k
    ymax = 1300.0
    concs = cfg["concurrencies"]
    xs = [px0 + (px1 - px0) * i / (len(concs) - 1) for i in range(len(concs))]

    def y_of(val):
        return py1 - (py1 - py0) * (val / ymax)

    for yv in [0, 200, 400, 600, 800, 1000, 1200]:
        yy = y_of(yv)
        d.line([px0, yy, px1, yy], fill=FRAME if yv == 0 else GRID, width=(2 if yv == 0 else 1) * k)
        rtext(d, px0 - 12 * k, yy - 8 * k, f"{yv:,}", fm(12, False, k), GRAY)
    d.text((34 * k, py0 - 26 * k), "Aggregate tok/s", font=fm(11, True, k), fill=GRAY)

    for i, c in enumerate(concs):
        xx = xs[i]
        d.line([xx, py0, xx, py1], fill=GRID, width=1 * k)
        lbl = f"{c}x"
        lw = d.textlength(lbl, font=fm(13.5, True, k))
        d.text((xx - lw / 2, py1 + 12 * k), lbl, font=fm(13.5, True, k), fill=WHITE)
    center(d, py1 + 40 * k, "Concurrent Active Streams", fm(12, False, k), GRAY, px0 + px1)

    label_ys = []
    x8_ys = []
    for s in cfg["series"]:
        col = tuple(s["color"])
        pts = [(xs[i], y_of(v)) for i, v in enumerate(s["vals"])]
        for i in range(len(pts) - 1):
            d.line([pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]], fill=col, width=5 * k)
        for i, (x, y) in enumerate(pts):
            r = 6 * k
            d.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=BG, width=2 * k)
            if i == 3:
                v8 = s["vals"][i]
                ly8 = y - 23 * k
                for py8 in x8_ys:
                    if abs(ly8 - py8) < 20 * k:
                        ly8 = y + 10 * k
                x8_ys.append(ly8)
                d.text((x - 20 * k, ly8), f"{v8:.0f}", font=fm(11.5, True, k), fill=col)

        end_y = pts[-1][1] - 12 * k
        for prev_y in label_ys:
            if abs(end_y - prev_y) < 38 * k:
                end_y = prev_y + 38 * k
        label_ys.append(end_y)
        v1, v16 = s["vals"][0], s["vals"][-1]
        d.line([pts[-1][0] + 8 * k, pts[-1][1], px1 + 14 * k, end_y + 10 * k], fill=col, width=2 * k)
        d.text((px1 + 20 * k, end_y), f"{s['name']} ({s['scale']})", font=fm(12.5, True, k), fill=col)
        d.text((px1 + 20 * k, end_y + 17 * k), f"1x {v1:.1f} -> 16x {v16:,.1f}", font=fm(11, False, k), fill=LIGHT)

    im.resize((W, H_log * S), Image.Resampling.LANCZOS).save(out)


def render_prefill_1m(cfg, out):
    k = SS
    H_log = 480
    w, h = LW * k, H_log * k
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    m = 14 * k
    d.rounded_rectangle([m, m, w - m, h - m], radius=10 * k, fill=CARD_BG, outline=FRAME, width=2 * k)

    draw_bolt(d, 38 * k, 46 * k, 26 * k)
    d.text((58 * k, 31 * k), "Full-Range Cold Prefill Throughput & TTFT (4K -> 1M, cached = 0)", font=fm(17.5, True, k), fill=WHITE)
    d.text((58 * k, 62 * k), "100% Raw Wall-Clock Rate = Prompt Tokens / Cold TTFT (Zero Overhead Subtraction)", font=fm(11, False, k), fill=GRAY)

    labels = cfg["labels"]
    e2e = cfg["e2e_tps"]
    ttft = cfg["ttft_s"]
    n = len(labels)

    px0, py0, px1, py1 = 92 * k, 122 * k, 872 * k, 392 * k
    ymin, ymax = 10000.0, 20000.0

    def y_of(v):
        return py1 - (py1 - py0) * ((v - ymin) / (ymax - ymin))

    for yv in range(10000, 20001, 2000):
        yy = y_of(yv)
        d.line([px0, yy, px1, yy], fill=FRAME if yv == 10000 else GRID, width=(2 if yv == 10000 else 1) * k)
        rtext(d, px0 - 12 * k, yy - 8 * k, f"{yv // 1000}k", fm(12, False, k), GRAY)
    d.text((34 * k, py0 - 26 * k), "Cold Prefill tok/s", font=fm(11, True, k), fill=GOLD)

    ry_hi, ry_lo = y_of(18500), y_of(17500)
    d.rectangle([px0 + 2 * k, ry_hi, px1, ry_lo], fill=(32, 26, 12))
    draw_dashed_line(d, px0, ry_hi, px1, ry_hi, GOLD_SOFT, 2 * k, 10 * k, 6 * k)
    d.text((px0 + 14 * k, ry_hi + 5 * k), "GPU Tensor-Core Kernel Roofline Band: 17.5k - 18.5k tok/s (95% - 98.3%)", font=fm(11, True, k), fill=GOLD)

    xs = [px0 + (px1 - px0) * i / (n - 1) for i in range(n)]
    for i, (lb, ts) in enumerate(zip(labels, ttft)):
        d.line([xs[i], py0, xs[i], py1], fill=GRID, width=1 * k)
        lw = d.textlength(lb, font=fm(13, True, k))
        d.text((xs[i] - lw / 2, py1 + 10 * k), lb, font=fm(13, True, k), fill=WHITE)
        t_str = f"{ts * 1000:.0f}ms" if ts < 1.0 else f"{ts:.2f}s"
        tw = d.textlength(t_str, font=fm(11, False, k))
        d.text((xs[i] - tw / 2, py1 + 30 * k), t_str, font=fm(11, False, k), fill=CYAN)

    pts = [(xs[i], y_of(v)) for i, v in enumerate(e2e)]
    for i in range(len(pts) - 1):
        d.line([pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]], fill=GOLD, width=6 * k)
    for i, (x, y) in enumerate(pts):
        r = 7 * k
        d.ellipse([x - r, y - r, x + r, y + r], fill=GOLD, outline=BG, width=2 * k)
        v_txt = f"{e2e[i] / 1000:.2f}k"
        vw = d.textlength(v_txt, font=fm(12, True, k))
        if i == 0:
            d.text((x + 6 * k, y - 26 * k), v_txt, font=fm(12, True, k), fill=WHITE)
        elif i in (4, 5, 6, 8):
            d.text((x - vw / 2, y + 15 * k), v_txt, font=fm(12, True, k), fill=WHITE)
        else:
            d.text((x - vw / 2, y - 26 * k), v_txt, font=fm(12, True, k), fill=WHITE)

    d.text((34 * k, h - 34 * k), "Bottom row (cyan) = Cold TTFT  ·  4K includes ~75ms 1-pass draft-window build; 1M (983,059 tok) completes in 60.70 s", font=fm(10.5, False, k), fill=DIM)
    im.resize((W, H_log * S), Image.Resampling.LANCZOS).save(out)


def render_claude_pd(cfg, out):
    k = SS
    H_log = 480
    w, h = LW * k, H_log * k
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    m = 14 * k
    d.rounded_rectangle([m, m, w - m, h - m], radius=10 * k, fill=CARD_BG, outline=FRAME, width=2 * k)

    draw_bolt(d, 38 * k, 46 * k, 26 * k)
    d.text((58 * k, 31 * k), "Claude Code (/v1/messages) Multi-Turn Interleaved P+D Benchmark", font=fm(18, True, k), fill=WHITE)
    d.text((58 * k, 62 * k), "Non-Disaggregated 4-Node Ring  ·  Hot Draft Continuation (given_verify_mask) + 16-Row P+D Piggyback", font=fm(11, False, k), fill=GRAY)

    levels = cfg["levels"]

    # Left half: Warm Turn TTFT P50 (ms, lower is faster)
    lx0, ly0, lx1, ly1 = 76 * k, 134 * k, 434 * k, 398 * k
    d.text((lx0 - 10 * k, ly0 - 28 * k), "Warm Turn TTFT P50 (ms, lower = faster)", font=fm(12.5, True, k), fill=GOLD)
    tmax = 3500.0
    for yv in [0, 1000, 2000, 3000]:
        yy = ly1 - (ly1 - ly0) * (yv / tmax)
        d.line([lx0, yy, lx1, yy], fill=FRAME if yv == 0 else GRID, width=1 * k)
        rtext(d, lx0 - 8 * k, yy - 7 * k, f"{yv}", fm(11.5, False, k), GRAY)

    gw = (lx1 - lx0) / len(levels)
    bw = 36 * k
    for i, lv in enumerate(levels):
        cx = lx0 + gw * (i + 0.5)
        v0 = cfg["warm_ttft_v020"][i]
        v1 = cfg["warm_ttft_v021"][i]
        y0 = ly1 - (ly1 - ly0) * (v0 / tmax)
        y1 = ly1 - (ly1 - ly0) * (v1 / tmax)
        d.rounded_rectangle([cx - bw - 4 * k, y0, cx - 4 * k, ly1], radius=4 * k, fill=(75, 82, 96))
        d.rounded_rectangle([cx + 4 * k, y1, cx + bw + 4 * k, ly1], radius=4 * k, fill=GOLD)
        rtext(d, cx - 4 * k, y0 - 20 * k, f"{v0:,.0f}", fm(11, False, k), GRAY)
        d.text((cx + 4 * k, y1 - 21 * k), f"{v1:,.0f}ms", font=fm(11.5, True, k), fill=GOLD)
        if i == 2:
            btxt = "4.66x faster"
            btw = d.textlength(btxt, font=fm(11.5, True, k))
            bx = cx + 4 * k + bw / 2 - (btw + 16 * k) / 2
            d.rounded_rectangle([bx, y1 - 54 * k, bx + btw + 16 * k, y1 - 28 * k], radius=5 * k, fill=(20, 42, 26), outline=EMERALD, width=2 * k)
            d.text((bx + 8 * k, y1 - 49 * k), btxt, font=fm(11.5, True, k), fill=EMERALD)
        lw = d.textlength(lv, font=fm(12, True, k))
        d.text((cx - lw / 2, ly1 + 12 * k), lv, font=fm(12, True, k), fill=WHITE)

    # Right half: Pure Generation tok/s + Total Ctx+Gen tok/s
    rx0, ry0, rx1, ry1 = 496 * k, 134 * k, 854 * k, 398 * k
    d.text((rx0 - 8 * k, ry0 - 28 * k), "Interleaved Pure Gen & Total Ctx+Gen (tok/s)", font=fm(12.5, True, k), fill=EMERALD)
    gmax = 300.0
    for yv in [0, 100, 200, 300]:
        yy = ry1 - (ry1 - ry0) * (yv / gmax)
        d.line([rx0, yy, rx1, yy], fill=FRAME if yv == 0 else GRID, width=1 * k)
        rtext(d, rx0 - 8 * k, yy - 7 * k, f"{yv}", fm(11.5, False, k), GRAY)

    gw2 = (rx1 - rx0) / len(levels)
    bw2 = 58 * k
    for i, lv in enumerate(levels):
        cx = rx0 + gw2 * (i + 0.5)
        g1 = cfg["gen_tps_v021"][i]
        cg1 = cfg["ctx_gen_v021"][i]
        s1 = cfg["tok_per_step_v021"][i]
        y1 = ry1 - (ry1 - ry0) * (g1 / gmax)
        d.rounded_rectangle([cx - bw2 / 2, y1, cx + bw2 / 2, ry1], radius=5 * k, fill=EMERALD)
        g_txt = f"{g1:.1f} gen/s"
        gw_t = d.textlength(g_txt, font=fm(12, True, k))
        d.text((cx - gw_t / 2, y1 - 40 * k), g_txt, font=fm(12, True, k), fill=EMERALD)
        sub_txt = f"{cg1:,} ctx+gen · {s1:.1f}/step"
        sw_t = d.textlength(sub_txt, font=fm(10, False, k))
        d.text((cx - sw_t / 2, y1 - 21 * k), sub_txt, font=fm(10, False, k), fill=LIGHT)
        lw = d.textlength(lv, font=fm(12, True, k))
        d.text((cx - lw / 2, ry1 + 12 * k), lv, font=fm(12, True, k), fill=WHITE)

    d.rectangle([36 * k, h - 36 * k, 50 * k, h - 24 * k], fill=(75, 82, 96))
    d.text((58 * k, h - 38 * k), "v0.2.0 Baseline", font=fm(11, False, k), fill=GRAY)
    d.rectangle([196 * k, h - 36 * k, 210 * k, h - 24 * k], fill=GOLD)
    d.text((218 * k, h - 38 * k), "v0.2.1 Auto Policy (:8000 supports <200ms zero-restart switch: Normal / Auto / Prefill / Custom)", font=fm(11, False, k), fill=LIGHT)

    im.resize((W, H_log * S), Image.Resampling.LANCZOS).save(out)


if __name__ == "__main__":
    nums = json.load(open(sys.argv[1]))
    od = sys.argv[2]
    os.makedirs(od, exist_ok=True)
    render_banner(nums["banner"], os.path.join(od, "banner.png"))
    render_decode_peak(nums["decode_peak"], os.path.join(od, nums["decode_peak"]["file"]))
    render_decode_scaling(nums["decode_scaling"], os.path.join(od, "chart-decode-scaling.png"))
    render_prefill_1m(nums["prefill_1m"], os.path.join(od, "chart-prefill-1m.png"))
    render_claude_pd(nums["claude_pd"], os.path.join(od, "chart-claude-pd.png"))
    print("ok: generated all 5 full-width Retina English sparking assets")
