#!/usr/bin/env python3
"""
LENTERA DI BULAN RETAK  (残月孤灯)  -- film pendek donghua orisinal, dibuat 100% dengan kode.
Cerita, tokoh, dan dunia: orisinal. Tidak ada aset/IP pihak lain.

Pemakaian:
  python3 make_film.py still 3 20 40      # simpan frame uji pada detik tertentu
  python3 make_film.py frames             # render semua frame (paralel)
  python3 make_film.py audio              # sintesis musik -> wav
  python3 make_film.py mux                # gabung jadi mp4
"""
import math, sys, os, wave, subprocess, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool

W, H, FPS = 1280, 720, 24
DUR = 96.0
NF = int(DUR * FPS)
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("FILM_WORK", "/tmp/claude-0/s/621087511634/scratchpad")
FRAMES = os.path.join(WORK, "frames")
WAV = os.path.join(WORK, "lentera.wav")
OUT = os.path.join(HERE, "lentera_di_bulan_retak.mp4")

# ------------------------------------------------------------------ util
def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def lerp(a, b, t):
    return a + (b - a) * t

def mixc(c1, c2, t):
    return np.array(c1, float) * (1 - t) + np.array(c2, float) * t

def font(paths, size):
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default(size)

F_SUB = font(["/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"], 30)
F_TITLE = font(["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"], 66)
F_SMALL = font(["/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"], 24)
F_CJK = font(glob.glob("/usr/share/fonts/truetype/wqy/*") + glob.glob("/usr/share/fonts/truetype/noto/*CJK*"), 70)

# ------------------------------------------------------------------ timeline
def f_crack(t):  return float(smooth((t - 76.5) / 7))               # retakan bulan menyala emas
def f_dark(t):   return float(smooth((t - 25) / 16) * (1 - smooth((t - 77.5) / 6)))  # pasang kabut hitam
def f_gold(t):   return float(smooth((t - 60) / 8) * (1 - smooth((t - 86) / 4)))     # cahaya emas kebangkitan
def f_dawn(t):   return float(smooth((t - 83) / 9))                  # fajar
def cam_x(t):    return 5 * t + 26 * np.clip(t - 12, 0, 13) + 10 * np.clip(t - 50, 0, 40)

BOUNDS = [12, 25, 38, 50, 62, 74, 86]

SUBS = [
    (1.0, 5.6, "Seribu tahun lalu, bulan di atas Gunung Qingwu retak."),
    (6.2, 11.4, "Sejak malam itu, langit tak pernah benar-benar terang lagi."),
    (13.0, 18.6, "Di seribu anak tangga, seorang penjaga lentera masih mendaki."),
    (19.2, 24.2, "Namanya Xiao Wen. Tak punya kultivasi. Tak punya pedang."),
    (26.0, 31.4, "Dari retakan itu, kabut hitam turun, memakan cahaya satu per satu."),
    (32.4, 37.4, "Lentera di lembah padam, satu demi satu."),
    (39.0, 44.4, "Tinggal satu yang menyala. Lenteranya."),
    (45.0, 49.4, "Api kecil yang ia jaga selama sepuluh tahun."),
    (51.0, 56.0, "Dari kabut, sesuatu bangkit: Sang Bayangan Tanpa Bulan."),
    (57.0, 61.4, "“Padamkan apimu, penjaga. Tak ada lagi yang perlu dijaga.”"),
    (63.0, 68.0, "Xiao Wen tidak mundur."),
    (68.6, 73.6, "Apinya tak pernah meminta kekuatan. Ia hanya menolak padam."),
    (74.6, 79.0, "Dan api itu menjawab."),
    (80.0, 85.2, "Bayangan pecah menjadi seribu kunang-kunang emas."),
    (87.0, 91.4, "Retak di bulan tak pernah menutup. Tapi kini ia bersinar."),
]

# ------------------------------------------------------------------ precompute
rng = np.random.default_rng(7)
GW, GH = 320, 180
GX, GY = np.meshgrid(np.arange(GW, dtype=np.float32), np.arange(GH, dtype=np.float32))

def make_mist(seed, Wt=2560, Ht=200):
    r = np.random.default_rng(seed)
    x = np.arange(Wt)[None, :] / Wt
    y = np.arange(Ht)[:, None] / Ht
    m = np.zeros((Ht, Wt), np.float32)
    for _ in range(9):
        kx = r.integers(2, 14); ky = r.integers(1, 4)
        m += r.uniform(.4, 1) * np.sin(2 * np.pi * (kx * x + ky * y) + r.uniform(0, 6.28))
    m = (m - m.min()) / (m.max() - m.min())
    m = m ** 2.0
    env = np.sin(np.pi * np.linspace(0, 1, Ht))[:, None] ** 1.5
    return np.tile((m * env).astype(np.float32), (1, 2))

MIST = [make_mist(s) for s in (1, 2, 3, 4)]

# layers: (base_y, parallax, [spire params])
LAYERS = []
for i, (by, par, amp) in enumerate([(395, 0.10, 150), (445, 0.22, 170), (500, 0.40, 150), (555, 0.65, 120), (625, 1.0, 55)]):
    r = np.random.default_rng(100 + i)
    xs = np.arange(W + 1600, dtype=np.float32)
    y = by + 22 * np.sin(xs * r.uniform(.004, .008) + r.uniform(0, 6)) + 10 * np.sin(xs * r.uniform(.02, .03) + r.uniform(0, 6))
    n = 9 + i * 2 if i < 4 else 14
    for _ in range(n):
        c = r.uniform(0, W + 1600); w = r.uniform(26, 70) * (1.3 - i * .15); h = r.uniform(.35, 1.0) * amp
        if i == 4:
            w = r.uniform(30, 90); h = r.uniform(.2, 1.0) * amp
        y = np.minimum(y, by - h * np.exp(-((xs - c) / w) ** 4 * 1.0) + 0)
    LAYERS.append((by, par, y))

STARS = [(rng.uniform(0, W), rng.uniform(0, 330), rng.uniform(0, 6.28), rng.uniform(.5, 1.6)) for _ in range(230)]
VLIGHTS = [(rng.uniform(0, W + 900), rng.uniform(515, 575), rng.uniform(26, 37), rng.uniform(0, 6.28)) for _ in range(46)]
PART = np.random.default_rng(11)
DK_N = 520
DK_S = PART.uniform(0, 1, DK_N); DK_SP = PART.uniform(.05, .12, DK_N)
DK_TX = PART.uniform(0, W, DK_N); DK_TY = PART.uniform(430, 700, DK_N); DK_PH = PART.uniform(0, 6.28, DK_N)
GD_N = 260
GD_S = PART.uniform(0, 1, GD_N); GD_PH = PART.uniform(0, 6.28, GD_N); GD_R = PART.uniform(.2, 1.0, GD_N)
FF_N = 420
FF_PH = PART.uniform(0, 6.28, FF_N); FF_AN = PART.uniform(0, 6.28, FF_N); FF_SP = PART.uniform(.4, 1.0, FF_N)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.55 * (((xx - W / 2) / (W / 1.55)) ** 2 + ((yy - H / 2) / (H / 1.45)) ** 2)).clip(.25, 1)[..., None]

MOON = (930, 168, 80)
CRACK = []  # zig-zag retakan dari bulan, meluas ke langit
_r = np.random.default_rng(5)
_x, _y = MOON[0] + 6, MOON[1] - MOON[2] - 6
for k in range(24):
    CRACK.append((_x, _y))
    _y += _r.uniform(9, 17) * (1 if k > 0 else 1)
    _x += _r.uniform(-12, 12)
CRACK_SKY = []
for b in range(3):
    pts = [(MOON[0] + _r.uniform(-30, 30), MOON[1] + _r.uniform(-20, 20))]
    ang = _r.uniform(0, 6.28)
    for k in range(14):
        ang += _r.uniform(-.7, .7)
        L = _r.uniform(25, 55)
        pts.append((pts[-1][0] + L * math.cos(ang), pts[-1][1] + L * math.sin(ang)))
    CRACK_SKY.append(pts)

# ------------------------------------------------------------------ glow helpers
def add_glow(buf, x, y, r, col, amp=1.0):
    cx, cy, s = x / 4, y / 4, max(r / 4, .6)
    x0, x1 = int(max(0, cx - 4 * s)), int(min(GW, cx + 4 * s + 1))
    y0, y1 = int(max(0, cy - 4 * s)), int(min(GH, cy + 4 * s + 1))
    if x1 <= x0 or y1 <= y0:
        return
    g = np.exp(-(((GX[y0:y1, x0:x1] - cx) ** 2 + (GY[y0:y1, x0:x1] - cy) ** 2) / (2 * s * s))) * amp
    buf[y0:y1, x0:x1] += g[..., None] * (np.array(col, np.float32) / 255)

def splat(buf, xs, ys, col, amp):
    ix = (np.asarray(xs) / 4).astype(int); iy = (np.asarray(ys) / 4).astype(int)
    ok = (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
    if buf.ndim == 3:
        np.add.at(buf, (iy[ok], ix[ok]), np.asarray(amp)[ok][:, None] * (np.array(col, np.float32) / 255))
    else:
        np.add.at(buf, (iy[ok], ix[ok]), np.asarray(amp)[ok])

def up(buf, blur=1.2):
    if buf.ndim == 3:
        im = Image.fromarray((np.clip(buf, 0, 1) * 255).astype(np.uint8))
    else:
        im = Image.fromarray((np.clip(buf, 0, 1) * 255).astype(np.uint8))
    im = im.filter(ImageFilter.GaussianBlur(blur)).resize((W, H), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255

def aa_poly(layer_size, draw_fn, SS=3):
    big = Image.new("RGBA", (layer_size[0] * SS, layer_size[1] * SS), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(big), SS)
    return big.resize(layer_size, Image.LANCZOS)

# ------------------------------------------------------------------ karakter: Xiao Wen
def sprite(S, face=1, phase=0.0, lant_raise=0.0, sway=0.0, rim=(255, 190, 100), SS=3, lantern_on=True):
    cw, ch = int(1.15 * S), int(1.25 * S)
    big = Image.new("RGBA", (cw * SS, ch * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    swing = math.sin(phase) * .035
    bob = abs(math.sin(phase)) * .012

    def P(x, y, ox=0.0, oy=0.0):
        return ((cw / 2 + face * (x + ox) * S) * SS, (ch - .08 * S - (y + oy) * S) * SS)

    def body(col, ox, oy):
        # jubah
        d.polygon([P(-.075, .75 + bob, ox, oy), P(.075, .75 + bob, ox, oy), P(.15 + swing, .04, ox, oy),
                   P(.05, .0, ox, oy), P(-.04 + swing, .035, ox, oy), P(-.14 + swing, .02, ox, oy)], fill=col)
        # jubah belakang berkibar
        d.polygon([P(-.02, .74 + bob, ox, oy), P(-.09, .62, ox, oy), P(-(.26 + sway), .33, ox, oy),
                   P(-(.33 + sway * 1.3), .12, ox, oy), P(-.13, .16, ox, oy)], fill=col)
        # lengan lentera
        hy = .58 + .24 * lant_raise
        d.line([P(.03, .72 + bob, ox, oy), P(.12, .64 + .1 * lant_raise, ox, oy), P(.19, hy, ox, oy)], fill=col, width=int(.048 * S * SS))
        d.line([P(-.03, .72 + bob, ox, oy), P(-.09 - swing, .55, ox, oy)], fill=col, width=int(.044 * S * SS))
        # kepala + caping
        hx, hyy, r = 0, .845 + bob, .052
        x0, y0 = P(hx - r, hyy + r, ox, oy); x1, y1 = P(hx + r, hyy - r, ox, oy)
        d.ellipse([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=col)
        d.polygon([P(-.16, .885 + bob, ox, oy), P(.16, .885 + bob, ox, oy), P(0, 1.005 + bob, ox, oy)], fill=col)
        d.line([P(-.04, .835 + bob, ox, oy), P(-.12 - sway * .5, .80, ox, oy), P(-.2 - sway, .70, ox, oy)], fill=col, width=int(.022 * S * SS))

    body(rim + (255,), .026, .014)
    body((36, 40, 74, 255), 0, 0)
    # lentera
    hy = .58 + .24 * lant_raise
    lx, ly = P(.205, hy - .075)
    if lantern_on:
        d.line([P(.19, hy), P(.205, hy - .03)], fill=(7, 7, 16, 255), width=max(1, int(.008 * S * SS)))
        d.rounded_rectangle([lx - .03 * S * SS, ly - .04 * S * SS, lx + .03 * S * SS, ly + .04 * S * SS],
                            radius=int(.02 * S * SS), fill=(255, 208, 120, 255), outline=(120, 50, 20, 255), width=max(1, int(.004 * S * SS)))
    img = big.resize((cw, ch), Image.LANCZOS)
    return img, (lx / SS, ly / SS), (cw / 2, ch - .08 * S)

def paste_sprite(img, sp, feet, scale_origin=None):
    im, lant, f = sp
    ox, oy = int(feet[0] - f[0]), int(feet[1] - f[1])
    img.paste(im, (ox, oy), im)
    return (ox + lant[0], oy + lant[1])

# ------------------------------------------------------------------ latar
def sky_colors(t):
    dark, gold, dawn = f_dark(t), f_gold(t), f_dawn(t)
    top = mixc((8, 10, 32), (4, 2, 12), dark * .9)
    bot = mixc((38, 34, 82), (26, 9, 38), dark * .9)
    top = mixc(top, (30, 24, 40), gold * .4); bot = mixc(bot, (120, 70, 50), gold * .55)
    top = mixc(top, (70, 85, 140), dawn); bot = mixc(bot, (250, 175, 120), dawn)
    return top, bot

def draw_background(t, cam, glow, soften=False):
    top, bot = sky_colors(t)
    g = np.linspace(0, 1, H)[:, None] ** 1.3
    col = (top[None, :] * (1 - g) + bot[None, :] * g).astype(np.uint8)
    img = Image.fromarray(np.repeat(col[:, None, :], W, axis=1))
    dr = ImageDraw.Draw(img)
    dawn = f_dawn(t)
    # bintang
    for (sx, sy, ph, sz) in STARS:
        a = (0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 1.7 + ph))) * (1 - dawn) * (1 - f_dark(t) * .6)
        if a > .05:
            c = int(255 * a)
            dr.ellipse([sx - sz, sy - sz, sx + sz, sy + sz], fill=(c, c, min(255, c + 20)))
    # bulan
    mx, my, mr = MOON
    crack = f_crack(t)
    halo_col = mixc((120, 140, 220), (255, 200, 110), crack)
    add_glow(glow, mx, my, 150, halo_col, .55 * (1 - dawn * .7))
    add_glow(glow, mx, my, 60, halo_col, .35)
    moon = aa_poly((mr * 2 + 8, mr * 2 + 8), lambda d, SS: d.ellipse([4 * SS, 4 * SS, (mr * 2 + 4) * SS, (mr * 2 + 4) * SS], fill=(228, 230, 248, 255)))
    img.paste(moon, (mx - mr - 4, my - mr - 4), moon)
    # bercak bulan
    for (ox, oy, rr) in [(-25, -15, 18), (20, 22, 24), (-8, 35, 12), (30, -28, 10)]:
        dr.ellipse([mx + ox - rr, my + oy - rr, mx + ox + rr, my + oy + rr], fill=(205, 208, 232))
    # retakan bulan (+ menjalar ke langit)
    ccol = tuple(int(v) for v in mixc((22, 18, 48), (255, 215, 130), crack))
    grow = 1.0 if t > 26 else float(smooth((t - 2) / 8))
    n = max(2, int(len(CRACK) * min(1.0, .35 + .65 * float(smooth((t - 1) / 6)))))
    dr.line(CRACK[:n], fill=ccol, width=4)
    if t > 25:
        for pts in CRACK_SKY:
            m = int(len(pts) * min(1, (t - 25) / 6))
            if m > 1:
                dr.line(pts[:m], fill=tuple(int(v) for v in mixc((70, 30, 110), (255, 215, 130), crack)), width=2)
    if crack > 0.01:
        for pts in CRACK_SKY:
            add_glow(glow, pts[len(pts) // 2][0], pts[len(pts) // 2][1], 60, (255, 200, 110), crack * .7)
        add_glow(glow, mx + 4, my, 40, (255, 215, 140), crack * .9)
    # gunung berlapis + kabut
    bots = bot_col = sky_colors(t)[1]
    for i, (by, par, ridge) in enumerate(LAYERS):
        off = int(cam * par) % 1600
        seg = ridge[off:off + W]
        pts = [(x, float(seg[x])) for x in range(0, W, 4)] + [(W, float(seg[W - 1]))]
        depth = i / 4
        base = mixc(bot_col * .9, (3, 4, 12), .25 + .72 * depth)
        base = mixc(base, (80, 55, 45), f_gold(t) * .15 * (1 - depth))
        dr.polygon([(0, H)] + pts + [(W, H)], fill=tuple(int(v) for v in base))
        if i < 4:
            m = MIST[i][:, (int(cam * (par + .15) + t * (8 + 5 * i)) % 2560):][:, :W]
            y0 = int(by - 105); y1 = y0 + 200
            reg = np.asarray(img.crop((0, y0, W, y1)), np.float32)
            a = (m * (0.55 - .08 * i))[..., None]
            fogc = mixc(bot_col, (255, 235, 215), .35 + dawn * .3)
            reg = reg * (1 - a) + fogc[None, None, :] * a
            img.paste(Image.fromarray(reg.astype(np.uint8)), (0, y0))
            dr = ImageDraw.Draw(img)
    # lampu desa di lembah
    lamp = 1.0
    for (lx, ly, th, ph) in VLIGHTS:
        px = (lx - cam * .55) % (W + 900) - 100
        if -10 < px < W + 10:
            if t < th:
                a = 1.0
            else:
                a = max(0.0, 1 - (t - th) * 1.6) * (0.6 + .4 * math.sin(t * 20 + ph))
            a = a * (1 - dawn)
            if a > .02:
                add_glow(glow, px, ly, 9, (255, 190, 100), .8 * a)
                dr.ellipse([px - 1.6, ly - 1.6, px + 1.6, ly + 1.6], fill=(255, 225, 160))
    return img

def foreground_posts(img, t, cam, glow, lit=True):
    dr = ImageDraw.Draw(img)
    for k in range(-1, 5):
        px = (k * 420 - cam * 1.0) % 2100 - 200
        if px < -60 or px > W + 60:
            continue
        py = 650
        col = (6, 6, 14)
        dr.rectangle([px - 8, py - 90, px + 8, py + 10], fill=col)
        dr.polygon([(px - 24, py - 90), (px + 24, py - 90), (px, py - 118)], fill=col)
        dr.rectangle([px - 14, py - 114, px + 14, py - 92], fill=col)
        on = lit and (t < 30 + k * 1.8)
        if on and f_dawn(t) < .6:
            dr.rectangle([px - 8, py - 108, px + 8, py - 96], fill=(255, 190, 100))
            add_glow(glow, px, py - 102, 22, (255, 185, 95), .55)
    # tanah depan
    dr.rectangle([0, 668, W, H], fill=(4, 4, 10))

# ------------------------------------------------------------------ efek
def dark_tide(t, dk):
    lvl = f_dark(t)
    if lvl < .01:
        return
    u = (t * DK_SP + DK_S) % 1.0
    sx, sy = MOON[0] + (DK_S - .5) * 60, MOON[1] + 40
    swirl = 90 * np.sin(6.28 * (u * 2 + DK_PH)) * (u * (1 - u)) * 4
    x = sx + (DK_TX - sx) * u + swirl
    y = sy + (DK_TY - sy) * (u ** .8) + 20 * np.sin(6.28 * u * 3 + DK_PH)
    amp = (np.sin(np.pi * u) ** .6) * lvl
    splat(dk, x, y, (1, 1, 1), amp * .9)
    # lautan kabut hitam di lembah
    base = np.zeros(GW, np.float32)
    yb = 640 / 4 - 55 * lvl * (1 + .08 * np.sin(np.arange(GW) / 9 + t * 1.3))
    for xi in range(GW):
        dk[int(max(0, yb[xi])):, xi] += lvl * .8

def gold_spiral(buf, hi, cx, cy, t, strength, radius=140, rising=0.0, n=GD_N):
    if strength < .01:
        return
    u = (t * .35 + GD_S) % 1.0
    ang = GD_PH + t * 2.2 * (1.2 - GD_R) + u * 6.28
    R = radius * (.25 + .75 * GD_R) * (0.4 + u)
    x = cx + R * np.cos(ang)
    y = cy + R * .55 * np.sin(ang) - u * 260 * rising
    a = strength * (np.sin(np.pi * u) ** .7)
    splat(buf, x, y, (255, 205, 110), a * .9)
    for k in range(0, n, 3):
        if a[k] > .25:
            hi.append((x[k], y[k], 1.3 + 1.4 * GD_R[k], a[k]))

def fireflies(buf, hi, cx, cy, t, t0, strength):
    if strength < .01:
        return
    e = max(0, t - t0)
    ang = FF_AN + FF_PH * .0
    r = e * (60 + 220 * FF_SP)
    x = cx + r * np.cos(ang) + 14 * np.sin(e * 2 + FF_PH)
    y = cy + r * .7 * np.sin(ang) - e * 26 * FF_SP + 10 * np.cos(e * 1.7 + FF_PH)
    a = strength * np.exp(-e * .12) * (.6 + .4 * np.sin(t * 6 + FF_PH))
    splat(buf, x, y, (255, 205, 100), a)
    for k in range(0, FF_N, 2):
        if a[k] > .1:
            hi.append((x[k], y[k], 1.6 + 1.2 * FF_SP[k], a[k]))

def beast(t, cx, cy, scale, alpha):
    """Sang Bayangan Tanpa Bulan: siluet asap dengan tanduk, mata, dan sulur."""
    if alpha < .01:
        return (None, None), None
    w, h = int(900 * scale), int(780 * scale)
    L = Image.new("RGBA", (w // 2, h // 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    ccx, ccy = w // 4, int(h * .58 / 2)
    R = 190 * scale / 2
    # badan
    pts = []
    for k in range(72):
        a = k / 72 * 6.28
        rr = R * (1 + .14 * math.sin(a * 5 + t * 2.1) + .07 * math.sin(a * 9 - t * 3.3))
        pts.append((ccx + rr * math.cos(a) * 1.25, ccy + rr * math.sin(a) * .95))
    d.polygon(pts, fill=(3, 1, 8, 255))
    # bahu
    d.polygon([(ccx - 330 * scale / 2, h // 2), (ccx - 230 * scale / 2, ccy + 40 * scale / 2), (ccx + 230 * scale / 2, ccy + 40 * scale / 2), (ccx + 330 * scale / 2, h // 2)], fill=(3, 1, 8, 255))
    # tanduk
    for s in (-1, 1):
        hp = [(ccx + s * 70 * scale / 2, ccy - 120 * scale / 2)]
        for k in range(1, 9):
            hp.append((ccx + s * (70 + 18 * k + 5 * k * k * .5) * scale / 2, ccy - (120 + 30 * k - 1.2 * k * k) * scale / 2 + 6 * math.sin(t * 2 + k)))
        d.line(hp, fill=(3, 1, 8, 255), width=int(26 * scale / 2))
    # sulur
    for k in range(9):
        a0 = k / 9 * 6.28
        sp = [(ccx + R * 1.1 * math.cos(a0), ccy + R * math.sin(a0) * .9)]
        for j in range(1, 10):
            sp.append((sp[-1][0] + 26 * scale / 2 * math.cos(a0 + .35 * math.sin(t * 1.8 + k + j * .6)), sp[-1][1] + 26 * scale / 2 * math.sin(a0 + .35 * math.sin(t * 1.8 + k + j * .6)) - 5 * scale / 2))
        d.line(sp, fill=(3, 1, 8, 255), width=max(2, int((16 - k % 3 * 3) * scale / 2)))
    smoke = L.filter(ImageFilter.GaussianBlur(7 * scale))
    purple = Image.new("RGBA", L.size, (80, 24, 120, 0))
    purple.putalpha(smoke.split()[3].point(lambda v: int(v * .55)))
    out = Image.alpha_composite(purple, L)
    out = out.resize((w, h), Image.BICUBIC)
    a = out.split()[3].point(lambda v: int(v * alpha))
    out.putalpha(a)
    eyes = [(cx - 52 * scale, cy - 18 * scale + 0), (cx + 52 * scale, cy - 18 * scale)]
    ox, oy = int(cx - w // 2), int(cy - int(h * .58))
    # penyesuaian: pusat badan = (w/2, .58h) -> eyes
    eyes = [(ox + w / 2 - 52 * scale, oy + h * .58 - 14 * scale), (ox + w / 2 + 52 * scale, oy + h * .58 - 14 * scale)]
    return (out, (ox, oy)), eyes

# ------------------------------------------------------------------ musik/teks overlay
def draw_text_center(dr, text, y, fnt, fill, alpha=1.0, shadow=True):
    tw = dr.textlength(text, font=fnt)
    x = (W - tw) / 2
    if shadow:
        for dx, dy in [(-2, 0), (2, 0), (0, 2), (0, -2), (2, 2), (-2, -2)]:
            dr.text((x + dx, y + dy), text, font=fnt, fill=(0, 0, 0))
    dr.text((x, y), text, font=fnt, fill=fill)

def overlay_text(img, t):
    for (a, b, s) in SUBS:
        if a <= t <= b:
            al = float(min(smooth((t - a) / .6), smooth((b - t) / .6)))
            lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            dr = ImageDraw.Draw(lay)
            tw = dr.textlength(s, font=F_SUB)
            x0 = (W - tw) / 2 - 22; y0 = 568
            dr.rounded_rectangle([x0, y0 - 8, x0 + tw + 44, y0 + 46], radius=10, fill=(0, 0, 0, int(110 * al)))
            dr.text(((W - tw) / 2, y0), s, font=F_SUB, fill=(245, 238, 220, int(255 * al)))
            img.paste(lay, (0, 0), lay)
            break
    # kartu judul pembuka
    if t < 4.2:
        al = float(min(smooth((t - .3) / 1.2), smooth((4.2 - t) / 1.0)))
        if al > 0:
            lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            dr = ImageDraw.Draw(lay)
            tw = dr.textlength("残月孤灯", font=F_CJK)
            dr.text(((W - tw) / 2, 255), "残月孤灯", font=F_CJK, fill=(230, 205, 150, int(255 * al)))
            img.paste(lay, (0, 0), lay)
    if t > 91.6:
        al = float(smooth((t - 91.6) / 1.2) * smooth((96 - t) / 1.0 + .0))
        lay = Image.new("RGBA", (W, H), (0, 0, 0, int(190 * al)))
        dr = ImageDraw.Draw(lay)
        for text, y, fnt, col in [("LENTERA DI BULAN RETAK", 255, F_TITLE, (245, 230, 190)),
                                   ("残月孤灯", 340, F_CJK, (230, 190, 120)),
                                   ("Bagian I  •  Bersambung", 440, F_SMALL, (200, 190, 170))]:
            tw = dr.textlength(text, font=fnt)
            dr.text(((W - tw) / 2, y), text, font=fnt, fill=col + (int(255 * al),))
        img.paste(lay, (0, 0), lay)

# ------------------------------------------------------------------ render satu frame
def scene_index(t):
    for i, b in enumerate(BOUNDS):
        if t < b:
            return i
    return len(BOUNDS)

def render(frame):
    t = frame / FPS
    si = scene_index(t)
    cam = cam_x(t)
    glow = np.zeros((GH, GW, 3), np.float32)
    dk = np.zeros((GH, GW), np.float32)
    hi = []          # percikan tajam (x, y, r, a)
    flash = 0.0

    if si == 3:  # ---- adegan 4: close-up lentera
        img = draw_background(t, 40 + t * 3, glow).filter(ImageFilter.GaussianBlur(9))
        glow[:] = 0
        dr = ImageDraw.Draw(img)
        e = (t - 38) / 12
        lx, ly = 640 + 6 * math.sin(t * .9), 300 + 8 * math.sin(t * 1.3)
        flick = 1 + .06 * math.sin(t * 17) + .04 * math.sin(t * 29)
        # tali + gagang
        dr.line([(lx, 0), (lx, ly - 150)], fill=(10, 8, 14), width=5)
        # badan lentera
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
        ld.ellipse([lx - 110, ly - 150, lx + 110, ly + 150], fill=(255, 168, 70, 255))
        ld.ellipse([lx - 80, ly - 125, lx + 80, ly + 125], fill=(255, 214, 130, 255))
        for k in range(-3, 4):
            ld.arc([lx + k * 26 - 26 + (abs(k) * 0), ly - 150, lx + k * 26 + 26, ly + 150], 90, 270, fill=(130, 60, 20, 255), width=3)
        ld.rectangle([lx - 60, ly - 160, lx + 60, ly - 138], fill=(15, 10, 18, 255))
        ld.rectangle([lx - 60, ly + 138, lx + 60, ly + 160], fill=(15, 10, 18, 255))
        lay = lay.filter(ImageFilter.GaussianBlur(1.2))
        img.paste(lay, (0, 0), lay)
        # api
        fl = Image.new("RGBA", (W, H), (0, 0, 0, 0)); fd = ImageDraw.Draw(fl)
        fh = 95 * flick * (1 + .6 * float(smooth((t - 45.5) / 3.5)))
        fx = lx + 6 * math.sin(t * 7)
        fd.polygon([(fx, ly - fh), (fx + 34, ly + 35), (fx, ly + 62), (fx - 34, ly + 35)], fill=(255, 150, 40, 235))
        fd.polygon([(fx + 2, ly - fh * .55), (fx + 18, ly + 38), (fx, ly + 54), (fx - 18, ly + 38)], fill=(255, 235, 170, 255))
        fl = fl.filter(ImageFilter.GaussianBlur(3.5))
        img.paste(fl, (0, 0), fl)
        add_glow(glow, lx, ly, 200 * flick, (255, 140, 50), .55)
        add_glow(glow, lx, ly, 70, (255, 200, 120), .35)
        # qi emas melingkar
        gold_spiral(glow, hi, lx, ly, t, float(smooth((t - 40) / 4)), radius=210, rising=.4)
        if t > 47.5:
            flash = float(smooth((t - 47.5) / 2.2)) * .25
    else:
        img = draw_background(t, cam, glow)
        dr = ImageDraw.Draw(img)
        # ---- karakter & elemen per adegan
        lant = None
        if si <= 2:   # 1-3: pendakian
            if si == 0:
                feet = None
            else:
                ph = t * 5.2
                sp = sprite(210, face=1, phase=ph, lant_raise=0, sway=.05 + .03 * math.sin(t * 2))
                feet = (420 + (35 * float(smooth((t - 12) / 6)) if si == 1 else 0) + (10 * (t - 25) if si == 2 else 0), 664)
                foreground_posts(img, t, cam, glow, lit=True)
                lant = paste_sprite(img, sp, feet)
            if si == 0:
                foreground_posts(img, t, cam, glow, lit=True)
                # penjaga kecil di kejauhan di tepi tebing
                sp = sprite(70, face=1, phase=0, SS=4)
                lant = paste_sprite(img, sp, (330, 626))
        elif si == 4:  # 5: bangkit sang bayangan
            foreground_posts(img, t, cam, glow, lit=False)
            sp = sprite(230, face=1, phase=0, lant_raise=.15 + .15 * float(smooth((t - 56) / 5)), sway=.02 + .02 * math.sin(t * 3))
            lant = paste_sprite(img, sp, (330, 664))
            rise = float(smooth((t - 50.5) / 4.5))
            (bimg, bpos), eyes = beast(t, 860, 760 - 215 * rise, 1.0, float(smooth((t - 50.5) / 3)))
            if bimg is not None:
                img.paste(bimg, bpos, bimg)
            ea = float(smooth((t - 53.5) / 1.5))
            if eyes and ea > .02:
                for (ex, ey) in eyes:
                    d2 = ImageDraw.Draw(img)
                    d2.polygon([(ex - 24, ey + 6), (ex + 18, ey - 10), (ex + 24, ey - 4), (ex - 18, ey + 14)], fill=(255, int(60 + 40 * ea), 90))
                    add_glow(glow, ex, ey, 34, (255, 50, 90), ea * .9)
        elif si >= 5:  # 6-8
            foreground_posts(img, t, cam, glow, lit=(t > 84))
            if si == 5:
                lr = float(smooth((t - 63.5) / 5))
                sp = sprite(230, face=1, phase=0, lant_raise=.25 + .75 * lr, sway=.05 + .05 * lr)
                feet = (330, 664)
            elif si == 6:
                sp = sprite(230, face=1, phase=0, lant_raise=1.0, sway=.08 + .06 * float(smooth((t - 76) / 2)))
                feet = (330 + 20 * float(smooth((t - 76) / 1.5)), 664)
            else:
                sp = sprite(150, face=1, phase=0, lant_raise=.1, sway=.02, rim=(255, 200, 140))
                feet = (560 + 4 * (t - 86), 640)
            lant = paste_sprite(img, sp, feet)
            # sang bayangan
            bt = t
            if si == 5:
                alpha = 1.0; by = 545
                (bimg, bpos), eyes = beast(bt, 880, by, 1.0 + .12 * float(smooth((t - 62) / 10)), alpha)
                img.paste(bimg, bpos, bimg)
                for (ex, ey) in eyes:
                    ImageDraw.Draw(img).polygon([(ex - 24, ey + 6), (ex + 18, ey - 10), (ex + 24, ey - 4), (ex - 18, ey + 14)], fill=(255, 100, 120))
                    add_glow(glow, ex, ey, 40, (255, 50, 90), .9)
            if si == 6:
                shatter = float(smooth((t - 77.4) / .6))
                if t < 77.6:
                    (bimg, bpos), eyes = beast(bt, 880, 545, 1.12, 1.0 - shatter)
                    if bimg is not None:
                        img.paste(bimg, bpos, bimg)
                        for (ex, ey) in eyes:
                            add_glow(glow, ex, ey, 40, (255, 50, 90), .9 * (1 - shatter))
                fireflies(glow, hi, 880, 520, t, 77.4, float(smooth((t - 77.4) / .8)))
                # serpihan hitam yang memudar
                if t > 77.4:
                    e = t - 77.4
                    a = np.linspace(0, 6.28, 160)
                    r = e * (140 + 160 * np.abs(np.sin(a * 5)))
                    splat(dk, 880 + r * np.cos(a), 520 + r * .8 * np.sin(a), (1, 1, 1), np.full(160, max(0, 1 - e * .4)))
            if si == 7:
                fireflies(glow, hi, 880, 520, t, 77.4, float(smooth((t - 77.4) / .8)) * (1 - smooth((t - 92) / 3)))
        # api lentera + cahaya
        if lant is not None:
            fl = 1 + .08 * math.sin(t * 17) + .05 * math.sin(t * 31)
            strength = 1.0
            if si >= 5:
                strength = 1.0 + .9 * float(smooth((t - 63) / 5)) * (1 - smooth((t - 85) / 3) * .6)
            add_glow(glow, lant[0], lant[1], 26 * strength * fl, (255, 180, 90), .9)
            add_glow(glow, lant[0], lant[1], 90 * strength, (255, 160, 70), .32 * strength)
            ImageDraw.Draw(img).ellipse([lant[0] - 5, lant[1] - 6, lant[0] + 5, lant[1] + 6], fill=(255, 238, 190))

        # ---- efek khusus
        dark_tide(t, dk)
        if si >= 5 and lant is not None and t < 86:
            gs = float(smooth((t - 62.5) / 4))
            gold_spiral(glow, hi, lant[0], lant[1], t, gs * (1 if t < 77 else .6), radius=190, rising=.8)
            # cincin emas melebar
            for k in range(4):
                e = (t - 64 - k * 1.2)
                if 0 < e < 4:
                    rr = e * 220
                    ring = np.exp(-(((np.hypot(GX * 4 - lant[0], (GY * 4 - lant[1]) * 1.6) - rr) / 14) ** 2)) * (1 - e / 4)
                    glow += ring[..., None] * np.array([255, 205, 120], np.float32) / 255 * .45 * float(smooth(gs * 2))
            # pilar cahaya naik dari lentera
            col = np.exp(-(((GX * 4 - lant[0]) / (26 + 20 * gs)) ** 2)) * (GY * 4 < lant[1]) * float(smooth((t - 66) / 4)) * (1 - smooth((t - 77.2) / 1.0) * .3)
            glow += col[..., None] * np.array([255, 215, 140], np.float32) / 255 * .32
        if 74.8 <= t <= 78.6:  # tebasan cahaya
            p = float(smooth((t - 74.8) / 1.6)); tail = max(0, p - .45)
            Ls = Image.new("L", (GW, GH), 0); ld = ImageDraw.Draw(Ls)
            ax, ay = 90 / 4, 640 / 4; bx, by2 = 900 / 4, 80 / 4; cxp, cyp = 330 / 4, 130 / 4
            def bez(u):
                return ((1 - u) ** 2 * ax + 2 * (1 - u) * u * cxp + u * u * bx, (1 - u) ** 2 * ay + 2 * (1 - u) * u * cyp + u * u * by2)
            segs = 40
            for k in range(segs):
                u0 = tail + (p - tail) * k / segs; u1 = tail + (p - tail) * (k + 1) / segs
                wdt = int(1 + 9 * math.sin(math.pi * (k + .5) / segs))
                ld.line([bez(u0), bez(u1)], fill=255, width=wdt)
            ls = np.asarray(Ls.filter(ImageFilter.GaussianBlur(.8)), np.float32) / 255
            glow += ls[..., None] * np.array([255, 235, 190], np.float32) / 255 * 1.4 * float(smooth((78.8 - t) / 1.2))
            if t > 76.6:
                flash = max(flash, float(smooth((t - 76.6) / .5) * smooth((78.4 - t) / 1.8)) * .5)
        if si == 7 or (si == 6 and t > 80):
            pass

    # ---- komposit akhir
    arr = np.asarray(img, np.float32)
    dk_up = up(dk, 1.6) if dk.any() else None
    if dk_up is not None:
        lvl = f_dark(t) if si != 6 or t < 77.4 else max(f_dark(t), .0)
        d3 = np.clip(dk_up * 1.4, 0, 1)[..., None]
        arr = arr * (1 - .82 * d3) + d3 * np.array([22, 6, 34], np.float32)
    gl = np.tanh(up(glow * 0.62, 1.4) * 1.1)
    arr = 255 - (255 - arr) * (1 - np.clip(gl, 0, 1))
    # bloom
    small = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((W // 8, H // 8), Image.BOX).filter(ImageFilter.GaussianBlur(3))
    bl = np.asarray(small.resize((W, H), Image.BICUBIC), np.float32)
    arr = arr + .28 * np.maximum(bl - 120, 0)
    # percikan tajam
    img2 = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if hi:
        d2 = ImageDraw.Draw(img2)
        for (x, y, r, a) in hi:
            c = int(255 * min(1, a * 1.3))
            d2.ellipse([x - r, y - r, x + r, y + r], fill=(255, min(255, 150 + c // 3), 80 + c // 6))
    arr = np.asarray(img2, np.float32)
    # kilat putih & fade antar adegan
    arr = arr + flash * 255
    fade = 1.0
    for b in BOUNDS:
        fade = min(fade, float(smooth(abs(t - b) / .45)))
    fade = min(fade, float(smooth(t / 1.6)), float(smooth((DUR - t) / 1.2)))
    arr = arr * fade
    arr = arr * VIG
    # butiran film
    gr = np.random.default_rng(frame).normal(0, 4.5, (H, W, 1)).astype(np.float32)
    arr = arr + gr
    img3 = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    overlay_text(img3, t)
    d3 = ImageDraw.Draw(img3)
    d3.rectangle([0, 0, W, 62], fill=(0, 0, 0)); d3.rectangle([0, H - 62, W, H], fill=(0, 0, 0))
    return img3

# ------------------------------------------------------------------ audio
SR = 44100
def synth_audio():
    n = int(DUR * SR)
    L = np.zeros(n, np.float32); R = np.zeros(n, np.float32)
    tt = np.arange(n, dtype=np.float32) / SR

    def add(buf, start, sig, gain=1.0):
        i0 = int(start * SR)
        if i0 >= n:
            return
        seg = sig[: max(0, n - i0)]
        buf[i0:i0 + len(seg)] += seg * gain

    def pluck(f, dur=3.0, bright=1.0):
        t = np.arange(int(dur * SR), dtype=np.float32) / SR
        s = np.zeros_like(t)
        for k, (m, a, dec) in enumerate([(1, 1.0, 1.6), (2.0, .5, 2.4), (3.01, .3, 3.2), (4.02, .18, 4.5), (5.1, .1, 6), (6.3, .06, 8)]):
            s += a * np.sin(2 * np.pi * f * m * t + .2 * k) * np.exp(-t * dec / max(.4, bright))
        s *= (1 - np.exp(-t * 400))
        click = np.random.default_rng(int(f)).normal(0, 1, len(t)).astype(np.float32) * np.exp(-t * 90) * .12
        return (s + click).astype(np.float32)

    def pad(f, a, b, gain):
        env = (smooth((tt - a) / 4) * (1 - smooth((tt - b) / 4)))
        s = (np.sin(2 * np.pi * f * tt) + .5 * np.sin(2 * np.pi * f * 2.005 * tt) + .25 * np.sin(2 * np.pi * f * 3 * tt)) * (.8 + .2 * np.sin(2 * np.pi * .13 * tt))
        return (s * env * gain).astype(np.float32)

    def drum(f=70, dur=1.2):
        t = np.arange(int(dur * SR), dtype=np.float32) / SR
        s = np.sin(2 * np.pi * (f + 90 * np.exp(-t * 18)) * t) * np.exp(-t * 4.5)
        s += np.random.default_rng(3).normal(0, 1, len(t)).astype(np.float32) * np.exp(-t * 40) * .25
        return s.astype(np.float32)

    def whoosh(dur, gain=.3):
        t = np.arange(int(dur * SR), dtype=np.float32) / SR
        nz = np.random.default_rng(9).normal(0, 1, len(t)).astype(np.float32)
        k = np.ones(220, np.float32) / 220
        nz = np.convolve(nz, k, "same")
        return (nz * np.sin(np.pi * t / dur) ** 2 * gain * 6).astype(np.float32)

    D = 146.83
    # pad / dron (D minor): intensitas mengikuti adegan
    for (f, a, b, g) in [(D / 2, 0, 96, .10), (D, 0, 96, .06), (D * 1.5, 12, 90, .045), (D * 2 * 1.189, 38, 80, .04), (D * 3, 60, 90, .035)]:
        for buf, pan in ((L, 1.0), (R, 1.0)):
            buf += pad(f, a, b, g * pan)
    # melodi pentatonik (D F G A C) -- dawai petik
    pent = {"D": 293.66, "F": 349.23, "G": 392.0, "A": 440.0, "C": 523.25, "d": 587.33, "f": 698.46, "a": 880.0}
    mel = [
        (2.0, "A"), (4.0, "D"), (6.2, "F"), (8.0, "G"), (10.0, "A"),                     # 1
        (13.0, "D"), (14.5, "F"), (16.0, "G"), (17.5, "A"), (19.5, "G"), (21.0, "F"), (22.5, "D"), # 2
        (26.0, "d"), (27.5, "C"), (29.0, "A"), (31.0, "G"), (33.0, "F"), (35.0, "D"), (36.5, "D"), # 3
        (39.0, "A"), (41.0, "C"), (43.0, "A"), (45.0, "G"), (46.5, "A"), (48.0, "d"),   # 4
        (51.0, "D"), (52.0, "D"), (54.0, "F"), (56.0, "G"), (58.0, "F"), (60.0, "D"),  # 5
        (63.0, "A"), (64.5, "d"), (66.0, "f"), (67.5, "d"), (69.0, "a"), (70.5, "f"), (72.0, "d"), # 6
        (74.8, "a"), (75.8, "d"), (79.0, "A"), (80.5, "d"), (82.0, "f"), (83.5, "a"),    # 7
        (86.5, "d"), (88.0, "A"), (89.5, "f"), (91.0, "d"), (92.5, "A"), (94.0, "D"),    # 8
    ]
    for k, (tm, nt) in enumerate(mel):
        s = pluck(pent[nt], 3.2, 1.0)
        add(L, tm, s, .20 * (1 if k % 2 == 0 else .8)); add(R, tm + .012, s, .20 * (1 if k % 2 else .8))
    # arpeggio naik saat kebangkitan
    for k, nt in enumerate(["D", "F", "G", "A", "C", "d", "f", "a"]):
        s = pluck(pent[nt], 2.5)
        add(L, 66 + k * .28, s, .14); add(R, 66.01 + k * .28, s, .14)
    # genderang adegan 5-7
    for tm in list(np.arange(52, 62, 1.0)) + list(np.arange(66, 74.5, .75)) + [74.9, 75.4, 75.9, 76.4, 77.0]:
        dm = drum(62 if tm < 66 else 78)
        add(L, tm, dm, .38); add(R, tm, dm, .38)
    dm = drum(48, 2.4); add(L, 77.3, dm, .9); add(R, 77.3, dm, .9)
    # whoosh transisi
    for tm, g in [(11.2, .25), (24.2, .25), (37.2, .3), (49.0, .3), (61.2, .3), (73.2, .3), (74.7, .5), (85.2, .3)]:
        w = whoosh(1.6, g); add(L, tm, w, 1); add(R, tm + .03, w[::-1], 1)
    # chime saat retakan emas
    for k, nt in enumerate(["a", "f", "d", "a"]):
        s = pluck(pent[nt] * 2 if nt != "a" else 1760, 4.0, 1.5)
        add(L, 80.5 + k * .4, s, .08); add(R, 80.52 + k * .4, s, .08)
    # reverb ruang (konvolusi FFT dengan IR peluruhan eksponensial)
    ir_len = int(1.8 * SR)
    ir = (np.random.default_rng(21).normal(0, 1, ir_len) * np.exp(-np.arange(ir_len) / (SR * .55))).astype(np.float32)
    def reverb(x):
        N = 1 << int(np.ceil(np.log2(len(x) + ir_len)))
        y = np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(ir, N), N)[: len(x)]
        return y.astype(np.float32)
    Lw, Rw = reverb(L), reverb(R)
    mixL = L * .75 + Lw * .12; mixR = R * .75 + Rw * .12
    peak = max(np.abs(mixL).max(), np.abs(mixR).max())
    fade = (smooth(tt / 1.5) * smooth((DUR - tt) / 2.5)).astype(np.float32)
    mixL = mixL / peak * .85 * fade; mixR = mixR / peak * .85 * fade
    st = (np.stack([mixL, mixR], 1) * 32767).astype(np.int16)
    with wave.open(WAV, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(st.tobytes())
    print("audio ok:", WAV)

# ------------------------------------------------------------------ main
def _work(f):
    render(f).save(os.path.join(FRAMES, "f%05d.jpg" % f), quality=93)
    return f

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    os.makedirs(FRAMES, exist_ok=True)
    if cmd == "still":
        for s in sys.argv[2:]:
            tsec = float(s)
            p = os.path.join(WORK, "still_%05.1f.png" % tsec)
            render(int(tsec * FPS)).save(p)
            print(p)
    elif cmd == "frames":
        a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        b = int(sys.argv[3]) if len(sys.argv) > 3 else NF
        with Pool(4) as p:
            for i, f in enumerate(p.imap_unordered(_work, range(a, b), chunksize=4)):
                if i % 100 == 0:
                    print("frame", i, "/", b - a, flush=True)
        print("frames done")
    elif cmd == "audio":
        synth_audio()
    elif cmd == "mux":
        subprocess.check_call(["ffmpeg", "-y", "-framerate", str(FPS), "-i", os.path.join(FRAMES, "f%05d.jpg"), "-i", WAV,
                               "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                               "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", OUT])
        print("ok:", OUT)
    else:
        print(__doc__)
