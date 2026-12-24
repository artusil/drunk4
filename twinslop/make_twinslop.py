#!/usr/bin/env python3
"""
ТВИНСЛОП ОТ АРЕНЫ 6.3 v2.0 — полная процедурная реконструкция кодом.
Ноль ИИ-кадров: вся графика рисуется numpy/cv2/PIL по кадрам.
v2: мопс с настоящими щеками и складками, крест-лазеры, свечение, виньетка,
частицы, блики, кинематографичный грейд, тряска камеры, вспышки.
"""
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
import subprocess, os, wave

W, H = 720, 1280
FPS = 30
os.makedirs("frames", exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

def clamp01(t): return max(0.0, min(1.0, t))
def ease(t):
    t = clamp01(t); return t * t * (3 - 2 * t)
def ease_out(t):
    t = clamp01(t); return 1 - (1 - t) ** 3
def elastic(t):
    t = clamp01(t)
    if t in (0, 1): return t
    return 2 ** (-9 * t) * math.sin((t * 8 - 0.75) * (2 * math.pi) / 3) + 1
def lerp(a, b, t): return a + (b - a) * t

def get_font(size, bold=True):
    for p in (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else
              ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]) + \
             ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def get_ru_font(size, bold=True): return get_font(size, bold)

# ================================================================= база
_rng = np.random.default_rng(42)
_STARS = _rng.random((260, 4))

def space_bg(t, tint=(8, 6, 26), star_col=(255, 255, 255), tint2=None, par=1.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), np.float32); img[:] = tint
    cx = W * (0.5 + 0.25 * math.sin(t * 0.3)); cy = H * (0.4 + 0.2 * math.cos(t * 0.23))
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    g = np.exp(-(d / (H * 0.45)) ** 2)
    img += g[..., None] * np.array(tint2 or (90, 30, 120), np.float32) * 0.55
    d2 = np.sqrt((xx - W * 0.2) ** 2 + (yy - H * 0.85) ** 2)
    img += np.exp(-(d2 / (H * 0.35)) ** 2)[..., None] * np.array((20, 60, 90), np.float32) * 0.4
    for sx, sy, sr, sp in _STARS:
        x = int(sx * W); y = int((sy * H + t * 6 * (0.4 + sr) * par) % H)
        tw = 0.55 + 0.45 * math.sin(t * 2.2 + sp * 6.28)
        r = max(1, int(sr * 2.2))
        cv2.circle(img, (x, y), r, (np.array(star_col, np.float32) * tw).tolist(), -1)
        if sr > 0.85 and tw > 0.9:  # яркие звёзды с лучами
            cv2.line(img, (x - 4, y), (x + 4, y), (255, 255, 255), 1)
            cv2.line(img, (x, y - 4), (x, y + 4), (255, 255, 255), 1)
    return img

def vignette(img, strength=0.35):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    v = 1 - strength * np.clip(d - 0.55, 0, 1) ** 1.5 * 3
    return img * v[..., None]

def grade(img, sat=1.15, contrast=1.06):
    """Киношный грейд: контраст + насыщенность + тёплые света."""
    img = (img - 128) * contrast + 128
    gray = img.mean(axis=2, keepdims=True)
    img = gray + (img - gray) * sat
    img[..., 0] *= 1.02; img[..., 2] *= 0.98
    return img

def bloom(img, thresh=200, k=21, amount=0.5):
    """Свечение ярких областей."""
    bright = np.clip(img - thresh, 0, 255)
    blur = cv2.GaussianBlur(bright, (k, k), 0)
    return img + blur * amount

def shake(img, t, amp):
    if amp <= 0: return img
    dx = int(math.sin(t * 91) * amp); dy = int(math.cos(t * 77) * amp)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)

# ================================================================= лазер
def draw_laser(img, p0, p1, color, t, width=5, glow=3.0, pulse=True, spark=True):
    col = np.array(color, np.float32)
    wob = math.sin(t * 40) * 0.6 if pulse else 0
    p1w = (p1[0], p1[1] + wob)
    for lw, a in [(int(width * 7), 0.12 * glow), (int(width * 4), 0.25 * glow),
                  (int(width * 2), 0.55 * glow), (width, 1.0)]:
        cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1w[0]), int(p1w[1])),
                 (col * min(a, 1)).tolist(), max(1, lw), cv2.LINE_AA)
    cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1w[0]), int(p1w[1])), (255, 255, 255),
             max(1, width // 2), cv2.LINE_AA)
    # вспышка-источник
    for r, a in [(width * 8, 0.18), (width * 5, 0.4), (width * 2.5, 0.85), (width, 1.2)]:
        cv2.circle(img, (int(p0[0]), int(p0[1])), int(r), (np.clip(col * a, 0, 255)).tolist(), -1)
    if spark:
        cv2.circle(img, (int(p0[0]), int(p0[1])), max(1, int(width * 0.8)), (255, 255, 255), -1)

def impact_sparks(img, p, t, color, n=10, rad=40):
    for i in range(n):
        a = t * 12 + i * (2 * math.pi / n)
        r = rad * (0.4 + 0.6 * abs(math.sin(t * 15 + i * 1.7)))
        x, y = int(p[0] + math.cos(a) * r), int(p[1] + math.sin(a) * r)
        c = np.clip(np.array(color, np.float32) * (1.2 - r / (rad * 1.5)), 0, 255)
        cv2.circle(img, (x, y), 3, c.tolist(), -1)

# ================================================================= МОПС v2
def draw_pug(img, cx, cy, s, t, eyes_laser=False, laser_col=(255, 30, 30),
             look=(0.0, 0.0), mood="angry", bob=True, laser_target=None):
    """Мопс v2: щёки, складки, надбровные дуги, мопсовский нос-пуговка."""
    if bob:
        cy += math.sin(t * 2.1) * s * 0.035
        cx += math.cos(t * 1.7) * s * 0.025
    fur = (201, 172, 142)
    fur_lt = (222, 196, 168)
    fur_dk = (128, 102, 86)
    muzzle = (74, 60, 58)
    ear = (40, 32, 32)
    def E(x, y, rx, ry, col, angle=0):
        cv2.ellipse(img, (int(cx + x * s), int(cy + y * s)),
                    (max(1, int(rx * s)), max(1, int(ry * s))), angle, 0, 360, col, -1)
    def EL(x, y, rx, ry, col, ang0, ang1, th, angle=0):
        cv2.ellipse(img, (int(cx + x * s), int(cy + y * s)),
                    (max(1, int(rx * s)), max(1, int(ry * s))), angle, ang0, ang1, col, max(1, int(th)))

    # грудь/тело
    E(0, 1.55, 1.15, 1.0, fur)
    E(0, 1.6, 0.85, 0.78, fur_lt)
    # плечи-лапы (как в оригинале — лапы на двери)
    E(-1.15, 1.5, 0.42, 0.34, fur_dk)
    E(1.15, 1.5, 0.42, 0.34, fur_dk)
    # уши — сложенные «пуговки» по бокам, тёмные
    E(-1.02, -0.42, 0.4, 0.52, ear, angle=-18)
    E(1.02, -0.42, 0.4, 0.52, ear, angle=18)
    E(-0.98, -0.38, 0.26, 0.36, (58, 46, 44), angle=-18)
    E(0.98, -0.38, 0.26, 0.36, (58, 46, 44), angle=18)
    # голова — широкая, с щеками
    E(0, 0, 1.06, 0.95, fur)
    E(-0.62, 0.35, 0.5, 0.45, fur_lt)   # левая щека
    E(0.62, 0.35, 0.5, 0.45, fur_lt)    # правая щека
    E(0, 0.55, 0.55, 0.4, fur_lt)       # подбородок
    # тёмная «маска» мопса вокруг глаз
    E(-0.42, -0.12, 0.5, 0.44, (150, 122, 104))
    E(0.42, -0.12, 0.5, 0.44, (150, 122, 104))
    # лоб: три глубокие складки-арки + вертикальная
    for i, yy in enumerate([-0.72, -0.56, -0.42]):
        EL(0, yy, 0.78 - i * 0.07, 0.11, fur_dk, 195, 345, s * 0.05)
        EL(0, yy + 0.035, 0.78 - i * 0.07, 0.11, (170, 142, 118), 195, 345, s * 0.022)
    cv2.line(img, (int(cx), int(cy - 0.62 * s)), (int(cx), int(cy - 0.26 * s)),
             fur_dk, max(2, int(s * 0.05)), cv2.LINE_AA)
    # брови-дуги (придают злость)
    if mood == "angry":
        cv2.line(img, (int(cx - 0.78 * s), int(cy - 0.52 * s)), (int(cx - 0.16 * s), int(cy - 0.3 * s)),
                 (60, 46, 42), max(3, int(s * 0.11)), cv2.LINE_AA)
        cv2.line(img, (int(cx + 0.78 * s), int(cy - 0.52 * s)), (int(cx + 0.16 * s), int(cy - 0.3 * s)),
                 (60, 46, 42), max(3, int(s * 0.11)), cv2.LINE_AA)
    # глаза: выпуклые, тёмные, с бликами
    ex_l, ex_r, ey = -0.43, 0.43, -0.16
    for exx in (ex_l, ex_r):
        E(exx, ey, 0.3, 0.32, (225, 218, 210))                        # склера
        E(exx + look[0] * 0.05, ey + look[1] * 0.05, 0.245, 0.265, (52, 38, 34))  # радужка
        E(exx + look[0] * 0.06, ey + look[1] * 0.06, 0.16, 0.18, (10, 8, 10))     # зрачок
        E(exx - 0.09 + look[0] * 0.04, ey - 0.11 + look[1] * 0.04, 0.06, 0.06, (255, 255, 255))
        E(exx + 0.07 + look[0] * 0.04, ey + 0.09 + look[1] * 0.04, 0.03, 0.03, (255, 255, 255))
        # нижнее веко
        EL(exx, ey + 0.12, 0.26, 0.26, (150, 122, 104), 20, 160, s * 0.045)
    # морда: приплюснутая, тёмная, с брылями
    E(0, 0.34, 0.58, 0.46, muzzle)
    E(-0.2, 0.3, 0.22, 0.2, (92, 76, 72))
    E(0.2, 0.3, 0.22, 0.2, (92, 76, 72))
    # нос-пуговка с ноздрями
    E(0, 0.16, 0.17, 0.12, (18, 14, 16))
    E(-0.06, 0.14, 0.04, 0.03, (60, 52, 54))
    E(0.06, 0.14, 0.04, 0.03, (60, 52, 54))
    # складки над носом
    EL(0, 0.02, 0.3, 0.12, fur_dk, 200, 340, s * 0.035)
    # рот
    if mood == "angry":
        cv2.line(img, (int(cx - 0.26 * s), int(cy + 0.55 * s)), (int(cx + 0.26 * s), int(cy + 0.55 * s)),
                 (30, 22, 22), max(2, int(s * 0.06)), cv2.LINE_AA)
        E(0, 0.62, 0.3, 0.12, (46, 34, 34))  # нижняя губа
    else:
        E(0, 0.56, 0.18, 0.13, (216, 116, 145))
    eye_pts = [(cx + ex_l * s + look[0] * 0.05 * s, cy + ey * s + look[1] * 0.05 * s),
               (cx + ex_r * s + look[0] * 0.05 * s, cy + ey * s + look[1] * 0.05 * s)]
    if eyes_laser:
        for i, p in enumerate(eye_pts):
            tgt = laser_target[i] if laser_target else (p[0] + 950, p[1] + math.sin(t * 25 + i) * 60 + (i * 80 - 40))
            draw_laser(img, p, tgt, laser_col, t + i * 0.07, width=max(3, int(s * 0.055)))
    return eye_pts

# ================================================================= КОТ v2
def draw_cat(img, cx, cy, s, t, eyes_laser=False, laser_col=(120, 160, 255), look=(0, 0), mood="cute"):
    cy += math.sin(t * 2.6 + 1) * s * 0.03
    cx += math.cos(t * 1.3) * s * 0.02
    white = (244, 240, 232); black = (54, 46, 42); ginger = (198, 130, 68); pink = (234, 152, 162)
    def E(x, y, rx, ry, col, angle=0):
        cv2.ellipse(img, (int(cx + x * s), int(cy + y * s)),
                    (max(1, int(rx * s)), max(1, int(ry * s))), angle, 0, 360, col, -1)
    # тело-подушка с пятнами
    E(0, 0.9, 1.3, 1.0, white)
    E(-0.8, 0.8, 0.52, 0.58, ginger, angle=15)
    E(0.85, 0.9, 0.48, 0.52, black, angle=-10)
    E(0.3, 1.3, 0.4, 0.3, ginger, angle=40)
    # передние лапки
    E(-0.55, 1.75, 0.3, 0.2, white); E(0.55, 1.75, 0.3, 0.2, white)
    # уши
    cv2.fillPoly(img, [np.array([[cx - 1.02 * s, cy - 0.5 * s], [cx - 0.58 * s, cy - 1.22 * s],
                                 [cx - 0.12 * s, cy - 0.62 * s]], np.int32)], black)
    cv2.fillPoly(img, [np.array([[cx + 1.02 * s, cy - 0.5 * s], [cx + 0.58 * s, cy - 1.22 * s],
                                 [cx + 0.12 * s, cy - 0.62 * s]], np.int32)], black)
    cv2.fillPoly(img, [np.array([[cx - 0.88 * s, cy - 0.58 * s], [cx - 0.58 * s, cy - 1.05 * s],
                                 [cx - 0.3 * s, cy - 0.64 * s]], np.int32)], pink)
    cv2.fillPoly(img, [np.array([[cx + 0.88 * s, cy - 0.58 * s], [cx + 0.58 * s, cy - 1.05 * s],
                                 [cx + 0.3 * s, cy - 0.64 * s]], np.int32)], pink)
    # голова
    E(0, 0, 1.08, 0.98, white)
    # пятна
    E(-0.6, -0.48, 0.55, 0.46, black, angle=-20)
    E(0.65, -0.42, 0.5, 0.44, ginger, angle=20)
    E(-0.22, -0.8, 0.32, 0.24, ginger, angle=5)
    E(0.85, 0.3, 0.3, 0.35, black, angle=30)
    # огромные глаза
    ex_l, ex_r, ey = -0.44, 0.44, -0.02
    iris = (122, 152, 98) if mood == "cute" else (110, 70, 150)
    for exx in (ex_l, ex_r):
        E(exx, ey, 0.37, 0.41, (252, 252, 252))
        E(exx + look[0] * 0.04, ey + look[1] * 0.04, 0.31, 0.35, iris)
        E(exx + look[0] * 0.05, ey + look[1] * 0.05, 0.22, 0.26, (12, 10, 14))
        E(exx - 0.12 + look[0] * 0.03, ey - 0.16, 0.09, 0.09, (255, 255, 255))
        E(exx + 0.09 + look[0] * 0.03, ey + 0.12, 0.045, 0.045, (255, 255, 255))
    # носик-сердечко и ротик «w»
    E(0, 0.34, 0.08, 0.055, pink)
    cv2.ellipse(img, (int(cx - 0.06 * s), int(cy + 0.44 * s)), (int(0.07 * s), int(0.06 * s)), 0, 0, 180, (90, 70, 70), 2)
    cv2.ellipse(img, (int(cx + 0.06 * s), int(cy + 0.44 * s)), (int(0.07 * s), int(0.06 * s)), 0, 0, 180, (90, 70, 70), 2)
    E(0, 0.55, 0.1, 0.075, (242, 132, 152))  # язычок
    # усы
    for sgn in (-1, 1):
        for i, dy in enumerate((0.32, 0.4, 0.48)):
            cv2.line(img, (int(cx + sgn * 0.28 * s), int(cy + dy * s)),
                     (int(cx + sgn * 1.2 * s), int(cy + (dy - 0.08 + i * 0.05) * s)),
                     (190, 190, 198), max(1, int(s * 0.014)), cv2.LINE_AA)
    eye_pts = [(cx + ex_l * s, cy + ey * s), (cx + ex_r * s, cy + ey * s)]
    if eyes_laser:
        for p in eye_pts:
            draw_laser(img, p, (p[0] - 950, p[1] + math.sin(t * 28) * 40 - 60), laser_col, t, width=max(3, int(s * 0.05)))
    return eye_pts

# ================================================================= машина v2
def draw_car_front_window(img, cx, cy, s, t, body_col=(45, 75, 130)):
    """Крупный план двери машины с открытым окном — как кадр 1 оригинала."""
    dark = tuple(int(c * 0.55) for c in body_col)
    light = tuple(min(255, int(c * 1.5)) for c in body_col)
    # дверь/стойка кузова
    cv2.rectangle(img, (0, int(cy - 1.9 * s)), (W, H), body_col, -1)
    # верхняя рамка окна
    pts = np.array([[0, cy - 1.9 * s], [W, cy - 2.1 * s], [W, cy - 1.5 * s], [0, cy - 1.4 * s]], np.int32)
    cv2.fillPoly(img, [pts], dark)
    # проём окна (тёмный салон)
    cv2.rectangle(img, (int(cx - 1.8 * s), int(cy - 1.45 * s)), (int(cx + 2.2 * s), int(cy + 0.75 * s)),
                  (22, 26, 36), -1)
    # тёплый свет в салоне
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx - cx) ** 2 + (yy - (cy - 0.3 * s)) ** 2) / (2 * (1.1 * s) ** 2)))
    img += g[..., None] * np.array((120, 80, 50), np.float32) * 0.6
    # блик-стекло сверху
    cv2.line(img, (int(cx - 1.8 * s), int(cy - 1.4 * s)), (int(cx + 2.2 * s), int(cy - 1.5 * s)),
             (150, 170, 200), max(2, int(0.05 * s)))
    # стекло двери (опущенное) — голубая полоса
    cv2.rectangle(img, (0, int(cy + 0.72 * s)), (W, int(cy + 1.0 * s)), light, -1)
    cv2.rectangle(img, (0, int(cy + 1.0 * s)), (W, H), body_col, -1)
    cv2.line(img, (0, int(cy + 1.0 * s)), (W, int(cy + 1.0 * s)), dark, max(2, int(0.04 * s)))
    # зеркало слева
    cv2.ellipse(img, (int(cx - 2.15 * s), int(cy + 0.1 * s)), (int(0.5 * s), int(0.62 * s)), 0, 0, 360,
                light, -1)
    cv2.ellipse(img, (int(cx - 2.15 * s), int(cy + 0.1 * s)), (int(0.36 * s), int(0.48 * s)), 0, 0, 360,
                (170, 190, 215), -1)
    return (cx, cy - 0.35 * s)  # позиция мопса в окне

# ================================================================= БОБ
def draw_bean(img, cx, cy, s, t, color=(205, 42, 62)):
    y = cy + math.sin(t * 3) * s * 0.06
    rot = 25 + math.sin(t * 1.4) * 8
    # аура
    for r, a in [(1.9, 0.12), (1.6, 0.22), (1.35, 0.4)]:
        cv2.circle(img, (int(cx), int(y)), int(s * r), tuple(int(c * a) for c in color), -1)
    cv2.ellipse(img, (int(cx), int(y)), (int(s * 0.78), int(s * 1.05)), rot, 0, 360, color, -1)
    cv2.ellipse(img, (int(cx - s * 0.18), int(y - s * 0.1)), (int(s * 0.5), int(s * 0.8)), rot, 0, 360,
                tuple(min(255, int(c * 1.3)) for c in color), -1)
    cv2.ellipse(img, (int(cx - s * 0.28), int(y - s * 0.35)), (int(s * 0.2), int(s * 0.32)), rot, 0, 360,
                (255, 225, 225), -1)
    # маленький блик-точка
    cv2.circle(img, (int(cx - s * 0.3), int(y - s * 0.5)), max(2, int(s * 0.07)), (255, 255, 255), -1)

# ================================================================= текст
def draw_text_outline(img, text, xy, size, fill=(255, 255, 255), outline=(0, 0, 0), ow=None, center=True):
    font = get_ru_font(size)
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)
    x, y = xy
    if center:
        bb = d.textbbox((0, 0), text, font=font)
        x -= (bb[2] - bb[0]) / 2; y -= (bb[3] - bb[1]) / 2
    if ow is None: ow = max(2, size // 12)
    if ow > 0:
        for dx in range(-ow, ow + 1):
            for dy in range(-ow, ow + 1):
                if dx * dx + dy * dy <= ow * ow:
                    d.text((x + dx, y + dy), text, font=font, fill=outline)
    d.text((x, y), text, font=font, fill=fill)
    return np.asarray(pil).astype(np.float32)

def draw_arc_text(img, text, cx, cy, radius, size, t, speed=0.6, fill=(255, 255, 255)):
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    font = get_ru_font(size)
    n = len(text)
    for i, ch in enumerate(text):
        if ch == ' ': continue
        ang = -math.pi / 2 + (i / n) * 2 * math.pi + t * speed
        x = cx + math.cos(ang) * radius; y = cy + math.sin(ang) * radius
        glyph = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glyph)
        for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2), (-2, 2), (2, -2)):
            gd.text((size * 0.5 + ox, size * 0.3 + oy), ch, font=font, fill=(0, 0, 0, 255))
        gd.text((size * 0.5, size * 0.3), ch, font=font, fill=fill + (255,))
        g = np.array(glyph.rotate(-math.degrees(ang + math.pi / 2), resample=Image.BICUBIC))
        gh, gw = g.shape[:2]
        x0, y0 = int(x - gw / 2), int(y - gh / 2)
        x1, y1 = x0 + gw, y0 + gh
        x0c, y0c = max(0, x0), max(0, y0); x1c, y1c = min(W, x1), min(H, y1)
        if x1c <= x0c or y1c <= y0c: continue
        sub = g[y0c - y0:y1c - y0, x0c - x0:x1c - x0]
        a = (sub[..., 3:4] / 255.0)
        arr = np.asarray(pil).astype(np.float32)
        arr[y0c:y1c, x0c:x1c] = arr[y0c:y1c, x0c:x1c] * (1 - a) + sub[..., :3].astype(np.float32) * a
        pil = Image.fromarray(arr.astype(np.uint8))
    return np.asarray(pil).astype(np.float32)

def add_caption(img, text="Твинслоп от Арены 6.3"):
    cv2.rectangle(img, (0, 0), (W, int(H * 0.155)), (0, 0, 0), -1)
    cv2.rectangle(img, (0, int(H * 0.845)), (W, H), (0, 0, 0), -1)
    return draw_text_outline(img, text, (W / 2, H * 0.085), 44, fill=(255, 255, 255), ow=0)

# ================================================================= СЦЕНЫ
def scene_title(t, dur):
    img = np.zeros((H, W, 3), np.float32)
    for sx, sy, sr, sp in _STARS[:90]:
        x, y = int(sx * W), int(sy * H)
        tw = max(0, math.sin(t * 3 + sp * 6.28)) ** 8
        cv2.circle(img, (x, y), 1, (255 * tw,) * 3, -1)
    k = ease_out(t / (dur * 0.4))
    img = draw_text_outline(img, "ТВИНСЛОП", (W / 2, H * 0.40), int(lerp(30, 68, k)))
    if t > dur * 0.3:
        k2 = elastic((t - dur * 0.3) / (dur * 0.35))
        img = draw_text_outline(img, "ОТ АРЕНЫ 6.3", (W / 2, H * 0.40 + 95), int(lerp(20, 58, k2)),
                                fill=(255, 60, 60))
    if t > dur * 0.55:
        blink = 0.6 + 0.4 * math.sin(t * 6)
        img = draw_text_outline(img, "бобы · лазеры · космос", (W / 2, H * 0.40 + 195), 32,
                                fill=(int(255 * blink), int(220 * blink), int(120 * blink)))
    if t > dur * 0.15:
        lk = ease_out((t - dur * 0.15) / (dur * 0.3))
        draw_laser(img, (W / 2 - 270 * lk, H * 0.40 + 145), (W / 2 + 270 * lk, H * 0.40 + 145),
                   (255, 40, 40), t, width=4, spark=False)
    return add_caption(img)

def scene_pug_car(t, dur):
    """Крупный план: мопс высовывается из окна синего седана, красные лазеры — сцена 1 оригинала."""
    img = dusk_bg_car(t)
    # кузов машины — нижняя треть, окно в верхней части
    body_col = (48, 78, 132)
    dark = tuple(int(c * 0.55) for c in body_col)
    light = tuple(min(255, int(c * 1.6)) for c in body_col)
    s = 190
    sill_y = H * 0.62                      # уровень опущенного стекла
    # небо/салон за машиной
    cv2.rectangle(img, (0, int(H * 0.18)), (W, int(sill_y - 220)), (18, 22, 34), -1)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx - W * 0.55) ** 2 + (yy - H * 0.38) ** 2) / (2 * 300 ** 2)))
    img += g[..., None] * np.array((110, 70, 45), np.float32) * 0.7   # тёплый салон
    # крыша/стойка окна
    pts = np.array([[0, H * 0.30], [W, H * 0.24], [W, H * 0.30], [0, H * 0.37]], np.int32)
    cv2.fillPoly(img, [pts], dark)
    # зеркало слева
    cv2.ellipse(img, (int(W * 0.06), int(sill_y - 120)), (95, 115), 0, 0, 360, light, -1)
    cv2.ellipse(img, (int(W * 0.06), int(sill_y - 120)), (70, 90), 0, 0, 360, (168, 190, 215), -1)
    # дверь: голубое стекло + кузов
    cv2.rectangle(img, (0, int(sill_y)), (W, int(sill_y + 55)), light, -1)
    cv2.rectangle(img, (0, int(sill_y + 55)), (W, H), body_col, -1)
    cv2.line(img, (0, int(sill_y + 55)), (W, int(sill_y + 55)), dark, 5)
    # ручка двери справа
    cv2.rectangle(img, (int(W * 0.78), int(sill_y + 120)), (int(W * 0.94), int(sill_y + 160)), dark, -1)
    cv2.rectangle(img, (int(W * 0.79), int(sill_y + 128)), (int(W * 0.93), int(sill_y + 152)), light, -1)
    # мопс высовывается из окна
    appear = elastic(clamp01(t / (dur * 0.22)))
    px = W * 0.46 + 100 * (1 - appear)
    py = sill_y - 210 + 140 * (1 - appear)
    ps = 160 * max(0.05, appear)
    if ps > 10:
        draw_pug(img, px, py, ps, t, eyes_laser=True, laser_col=(255, 40, 40), mood="angry",
                 laser_target=[(W + 100, py + 30), (W + 100, py + 110)])
        # лапы на стекле
        for off in (-0.85, 0.95):
            lx = px + off * ps
            cv2.ellipse(img, (int(lx), int(sill_y + 18)), (int(ps * 0.26), int(ps * 0.16)),
                        0, 0, 360, (201, 172, 142), -1)
            for k in range(3):
                cv2.ellipse(img, (int(lx - ps * 0.13 + k * ps * 0.13), int(sill_y + 26)),
                            (int(ps * 0.055), int(ps * 0.055)), 0, 0, 360, (160, 132, 110), -1)
    img = shake(img, t, 3 + 2 * math.sin(t * 30))
    img = bloom(img, thresh=190, k=25, amount=0.5)
    return add_caption(img)

def dusk_bg_car(t):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    k = np.clip(yy / H, 0, 1)
    top = np.array((16, 22, 52), np.float32); bot = np.array((200, 120, 70), np.float32)
    img = top * (1 - k[..., None]) + bot * k[..., None] ** 2.4
    sun = np.exp(-(((xx - W * 0.8) ** 2 + (yy - H * 0.3) ** 2) / (2 * 160 ** 2)))
    img += sun[..., None] * np.array((255, 180, 90), np.float32) * 0.7
    return img

def scene_menu_board(t, dur):
    """Табло фастфуда под лазерным обстрелом — сцена 2 оригинала."""
    img = np.full((H, W, 3), (230, 232, 238), np.float32)
    x0, y0, x1, y1 = 80, int(H * 0.2), 640, int(H * 0.63)
    cv2.rectangle(img, (x0 - 28, y0 - 28), (x1 + 28, y1 + 28), (252, 252, 254), -1)
    cv2.rectangle(img, (x0 - 28, y0 - 28), (x1 + 28, y1 + 28), (180, 182, 190), 3)
    cv2.rectangle(img, (x0, y0), (x1, y1), (36, 40, 52), -1)
    cv2.line(img, (x0, y1 - 54), (x1, y1 - 54), (190, 190, 190), 2)
    menu = ["55  Бургеры", "55  Картошка фри", "55  Такос", "55  Пирожки", "55  Газировка", "     -Кола"]
    font = get_ru_font(42)
    pil = Image.fromarray(img.astype(np.uint8)); d = ImageDraw.Draw(pil)
    for i, line in enumerate(menu):
        d.text((x0 + 44, y0 + 42 + i * 63), line, font=font, fill=(238, 238, 238))
    img = np.asarray(pil).astype(np.float32)
    for r in range(30, 95, 9):
        n = int(r / 4)
        for i in range(n):
            a = i / n * 6.283 + r * 0.3
            cv2.circle(img, (int(W / 2 + math.cos(a) * r), int(y1 + 135 + math.sin(a) * r)), 2, (45, 45, 52), -1)
    laser_t = t / dur
    target_i = min(len(menu) - 1, int(laser_t * len(menu)))
    ty = y0 + 42 + target_i * 63 + 22
    flick = 0.7 + 0.3 * math.sin(t * 45)
    draw_laser(img, (W + 90, ty - 250), (x0 + 150, ty), (255, 40, 40), t, width=7)
    draw_laser(img, (W + 90, ty - 190), (x0 + 270, ty + 10), (255, 70, 70), t + 1, width=7)
    # подпалина + искры + дым
    cv2.circle(img, (x0 + 150, int(ty)), int(11 + 4 * math.sin(t * 30)), (255, int(130 * flick), 40), -1)
    impact_sparks(img, (x0 + 150, ty), t, (255, 180, 80), n=8, rad=26)
    for i in range(4):
        sy = ty - 24 - ((t * 70 + i * 22) % 100)
        sa = 0.55 * (1 - ((t * 70 + i * 22) % 100) / 100)
        cv2.circle(img, (int(x0 + 150 + math.sin(t * 3 + i) * 10), int(sy)), 9, (190 * sa,) * 3, -1)
    img = shake(img, t, 2)
    return add_caption(img)

def scene_pug_frame(t, dur):
    """Мопс в рамке на чёрном — сцена 3 оригинала."""
    img = np.zeros((H, W, 3), np.float32)
    k = elastic(clamp01(t / (dur * 0.18)))
    fs = lerp(110, 255, k)
    cy = H * 0.5
    x0, y0, x1, y1 = int(W / 2 - fs), int(cy - fs), int(W / 2 + fs), int(cy + fs)
    cv2.rectangle(img, (x0, y0), (x1, y1), (150, 100, 80), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (200, 140, 100), -1)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx - W / 2) ** 2 + (yy - cy) ** 2) / (2 * (fs * 0.9) ** 2)))
    img += g[..., None] * np.array((90, 60, 40), np.float32)
    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 6)
    draw_pug(img, W / 2, cy + fs * 0.32, fs * 0.6, t, eyes_laser=True, laser_col=(255, 40, 40), mood="angry")
    img = bloom(img, thresh=200, k=19, amount=0.4)
    return add_caption(img)

def scene_beans_text(t, dur):
    """«БОБЫ БОБЫ БОБЫ» по кругу — сцена 4 оригинала."""
    img = np.zeros((H, W, 3), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (2 * 430 ** 2)))
    img += g[..., None] * np.array((40, 115, 62), np.float32)
    draw_pug(img, W / 2, H * 0.52, 205, t, eyes_laser=True, laser_col=(255, 30, 60), mood="angry")
    img = draw_arc_text(img, "БОБЫ БОБЫ БОБЫ БОБЫ БОБЫ БОБЫ ", W / 2, H * 0.5, 425, 76, t, speed=1.15)
    img = bloom(img, thresh=205, k=21, amount=0.35)
    return add_caption(img)

def scene_cat_laptop(t, dur):
    """Котёнок за ноутбуком — сцена 5 оригинала."""
    img = np.full((H, W, 3), (224, 228, 234), np.float32)
    cv2.rectangle(img, (0, int(H * 0.66)), (W, H), (198, 200, 208), -1)
    cv2.rectangle(img, (0, int(H * 0.66)), (W, int(H * 0.66) + 8), (170, 172, 180), -1)
    lx0, ly0, lx1, ly1 = 120, int(H * 0.36), 600, int(H * 0.66)
    cv2.rectangle(img, (lx0 - 10, ly0 - 10), (lx1 + 10, ly1 + 6), (188, 190, 198), -1)
    cv2.rectangle(img, (lx0, ly0), (lx1, ly1), (168, 170, 178), -1)
    cv2.rectangle(img, (lx0 + 16, ly0 + 12), (lx1 - 16, ly1 - 62), (38, 42, 54), -1)
    for i in range(8):
        w_line = 200 + (i * 53) % 220
        y_line = ly0 + 32 + i * 25
        col = [(110, 200, 120), (110, 160, 220), (220, 180, 110), (200, 120, 200)][i % 4]
        cv2.rectangle(img, (lx0 + 36, y_line), (lx0 + 36 + w_line, y_line + 11), col, -1)
        cv2.rectangle(img, (lx0 + 36 + w_line + 12, y_line), (lx0 + 36 + w_line + 12 + 40, y_line + 11),
                      (90, 96, 110), -1)
    for r in range(3):
        for c in range(11):
            kx = lx0 + 42 + c * 41; ky = ly1 - 52 + r * 17
            cv2.rectangle(img, (kx, ky), (kx + 33, ky + 11), (92, 94, 102), -1)
    pop = elastic(clamp01(t / (dur * 0.25)))
    s = 165 * max(0.05, pop)
    draw_cat(img, W / 2, H * 0.5 - 35, s, t, mood="cute", look=(math.sin(t * 1.5), -0.15))
    ic = np.clip(img, 0, 255).astype(np.uint8)
    for i in range(6):
        a = t * 2 + i * 1.05
        sx = W / 2 + math.cos(a) * 270; sy = H * 0.45 + math.sin(a * 1.3) * 170
        cv2.putText(ic, "+", (int(sx), int(sy)), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 190, 215), 2)
        cv2.putText(ic, "+", (int(sx) + 14, int(sy) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 235), 2)
    return add_caption(ic.astype(np.float32))

def scene_laser_chase(t, dur):
    """Погоня на гиперскорости — сцена 6 оригинала."""
    img = np.zeros((H, W, 3), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    k = np.clip(yy / H, 0, 1)
    img += (np.array((40, 125, 72), np.float32) * (1 - k[..., None])
            + np.array((28, 26, 88), np.float32) * k[..., None])
    # полосы скорости с размытием
    for i in range(34):
        y = (i * 47) % H
        ln = 80 + (i * 37) % 200
        x = (W * 2 - (t * (1000 + (i % 5) * 350) + i * 137)) % (W * 2) - W * 0.5
        c = 130 + (i % 4) * 30
        cv2.line(img, (int(x), y), (int(x + ln), y), (c, c + 25, c), 2 + (i % 2))
    ry = int(H * 0.56)
    cv2.rectangle(img, (0, ry - 42), (W, ry + 42), (246, 246, 246), -1)
    cv2.rectangle(img, (0, ry - 42), (W, ry - 34), (210, 210, 215), -1)
    wob = math.sin(t * 6) * 22
    pug_x = W * 0.68 + wob
    draw_pug(img, pug_x, ry - 12, 140, t, eyes_laser=False, mood="angry")
    cat_x = W * 0.22 - wob * 0.5
    col_red = (232, 42, 62)
    cv2.ellipse(img, (int(cat_x), ry - 10), (105, 125), 0, 0, 360, col_red, -1)
    cv2.ellipse(img, (int(cat_x - 20), ry - 160), (60, 55), 0, 0, 360, col_red, -1)
    cv2.fillPoly(img, [np.array([[cat_x - 65, ry - 205], [cat_x - 32, ry - 290], [cat_x, ry - 215]], np.int32)], col_red)
    cv2.fillPoly(img, [np.array([[cat_x + 65, ry - 205], [cat_x + 32, ry - 290], [cat_x, ry - 215]], np.int32)], col_red)
    cv2.circle(img, (int(cat_x - 26), int(ry - 172)), 15, (255, 255, 255), -1)
    cv2.circle(img, (int(cat_x + 26), int(ry - 172)), 15, (255, 255, 255), -1)
    cv2.circle(img, (int(cat_x - 24), int(ry - 172)), 7, (40, 10, 15), -1)
    cv2.circle(img, (int(cat_x + 24), int(ry - 172)), 7, (40, 10, 15), -1)
    draw_laser(img, (cat_x + 45, ry - 160), (pug_x - 50, ry - 70), (255, 60, 80), t, width=9)
    draw_laser(img, (cat_x + 45, ry - 135), (pug_x - 50, ry + 12), (255, 130, 130), t + 0.5, width=7)
    draw_laser(img, (pug_x - 50, ry - 45), (cat_x + 65, ry - 150), (255, 220, 120), t + 0.2, width=6)
    img = shake(img, t, 5)
    img = bloom(img, thresh=185, k=25, amount=0.5)
    return add_caption(img)

def scene_bean_space(t, dur):
    """Боб в космосе с огненным ореолом — сцена 7 оригинала."""
    img = space_bg(t, tint=(30, 22, 50), tint2=(120, 60, 40))
    cx, cy = W / 2, H * 0.5
    pulse = 1 + 0.07 * math.sin(t * 5)
    n = 48
    for rr, col in [(345, (190, 85, 38)), (312, (140, 55, 35)), (285, (95, 32, 38))]:
        pts = []
        for i in range(n):
            a = i / n * 2 * math.pi
            r = (rr + 26 * math.sin(a * 7 + t * 4) + 14 * math.sin(a * 13 - t * 6)) * pulse
            pts.append([cx + math.cos(a) * r, cy + math.sin(a) * r])
        cv2.fillPoly(img, [np.array(pts, np.int32)], col)
    draw_bean(img, cx, cy - 25, 175, t, color=(212, 42, 62))
    # искры вокруг боба
    for i in range(12):
        a = t * 3 + i * 0.523
        r = 230 + 40 * math.sin(t * 4 + i)
        cv2.circle(img, (int(cx + math.cos(a) * r), int(cy - 25 + math.sin(a) * r)), 3,
                   (255, 200, 120), -1)
    img = draw_text_outline(img, "БOБ", (W / 2, H * 0.79), 96, fill=(255, 220, 120))
    img = bloom(img, thresh=190, k=27, amount=0.55)
    return add_caption(img)

def scene_space_duel(t, dur):
    """Дуэль в космосе: крест-накрест лазеры, смена палитры — сцена 8 оригинала."""
    phase = t / dur
    if phase < 0.33:
        tint, tint2, lc1, lc2 = (10, 8, 30), (60, 20, 100), (80, 160, 255), (255, 60, 80)
    elif phase < 0.66:
        tint, tint2, lc1, lc2 = (6, 24, 10), (20, 110, 40), (60, 255, 120), (200, 80, 255)
    else:
        tint, tint2, lc1, lc2 = (26, 24, 8), (110, 90, 20), (90, 180, 255), (255, 60, 90)
    img = space_bg(t, tint=tint, tint2=tint2)
    cx1 = W * 0.24 + math.sin(t * 2) * 14
    cx2 = W * 0.76 - math.sin(t * 2) * 14
    # вертикальное разведение — лазеры идут настоящим крест-накрест, как в оригинале
    cy1 = H * 0.42 + math.sin(t * 3) * 12
    cy2 = H * 0.60 + math.cos(t * 2.6) * 12
    pug_eyes = draw_pug(img, cx1, cy1, 150, t, eyes_laser=False, mood="angry")
    cat_eyes = draw_cat(img, cx2, cy2, 165, t, eyes_laser=False, mood="cute")
    flick = 0.78 + 0.22 * math.sin(t * 50)
    # мопс (сверху слева) стреляет в оба глаза кота, кот (снизу справа) — в оба глаза мопса
    for i, pe in enumerate(pug_eyes):
        tgt = cat_eyes[i % 2]
        draw_laser(img, pe, tgt, lc1, t + i * 0.12, width=8)
    for i, ce in enumerate(cat_eyes):
        tgt = pug_eyes[i % 2]
        draw_laser(img, ce, tgt, lc2, t + 0.2 + i * 0.12, width=8)
    # вспышки в точках попадания
    for p in pug_eyes + cat_eyes:
        cv2.circle(img, (int(p[0]), int(p[1])), int(16 + 5 * math.sin(t * 25)), (255, 255, 255), -1)
    # искры в центре пересечения лучей
    mx, my = (cx1 + cx2) / 2, (cy1 + cy2) / 2
    impact_sparks(img, (mx, my), t, (255, 255, 255), n=14, rad=60)
    # тряска к финалу
    if phase > 0.8:
        img = shake(img, t, 2 + (phase - 0.8) * 60)
    img = bloom(img, thresh=180, k=27, amount=0.6)
    return add_caption(img)

def scene_outro(t, dur):
    img = np.zeros((H, W, 3), np.float32)
    k = elastic(clamp01(t / (dur * 0.25)))
    img = draw_text_outline(img, "ТВИНСЛОП ОТ АРЕНЫ 6.3", (W / 2, H * 0.42), int(lerp(24, 54, k)))
    img = draw_text_outline(img, "полностью написан кодом", (W / 2, H * 0.50), 36, fill=(120, 220, 140))
    img = draw_text_outline(img, "0 ИИ-кадров · 100% numpy + cv2", (W / 2, H * 0.56), 32, fill=(150, 170, 255))
    # мини-дуэль внизу
    pug_eyes = draw_pug(img, W * 0.28, H * 0.72, 100, t, eyes_laser=False, mood="angry")
    cat_eyes = draw_cat(img, W * 0.74, H * 0.72, 105, t, eyes_laser=False, mood="cute")
    for i, pe in enumerate(pug_eyes):
        draw_laser(img, pe, cat_eyes[(i + 1) % 2], (80, 160, 255), t + i * 0.1, width=6)
    for i, ce in enumerate(cat_eyes):
        draw_laser(img, ce, pug_eyes[(i + 1) % 2], (255, 80, 80), t + 0.15 + i * 0.1, width=6)
    img = bloom(img, thresh=190, k=23, amount=0.45)
    return add_caption(img, "Твинслоп от Арены 6.3")

# ================================================================= МОНТАЖ
SCENES = [
    ("title",       0.00, 1.60, scene_title),
    ("pug_car",     1.60, 3.40, scene_pug_car),
    ("menu_board",  3.40, 1.80, scene_menu_board),
    ("pug_frame",   5.20, 1.70, scene_pug_frame),
    ("beans_text",  6.90, 2.10, scene_beans_text),
    ("cat_laptop",  9.00, 2.00, scene_cat_laptop),
    ("laser_chase", 11.00, 2.40, scene_laser_chase),
    ("bean_space",  13.40, 1.90, scene_bean_space),
    ("space_duel",  15.30, 4.00, scene_space_duel),
    ("outro",       19.30, 2.00, scene_outro),
]
TOTAL = SCENES[-1][1] + SCENES[-1][2]

def finish(img, t, flash_times):
    for ft in flash_times:
        if 0 <= (t - ft) < 0.12:
            a = (1 - (t - ft) / 0.12) * 0.85
            img = img * (1 - a) + 255 * a
    img = vignette(img, 0.32)
    img = grade(img)
    return np.clip(img, 0, 255).astype(np.uint8)

def render_all():
    n_frames = int(TOTAL * FPS)
    print(f"Рендер {n_frames} кадров ({TOTAL:.1f} c, {FPS} fps, {W}x{H})...")
    flash_times = [s[1] for s in SCENES[1:]]
    for i in range(n_frames):
        t = i / FPS
        name, st, dur, fn = SCENES[-1]
        for s in SCENES:
            if s[1] <= t < s[1] + s[2]:
                name, st, dur, fn = s; break
        img = fn(t - st, dur)
        img = finish(img, t, flash_times)
        cv2.imwrite(f"frames/f_{i:05d}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if i % 60 == 0:
            print(f"  кадр {i}/{n_frames} ({name})", flush=True)
    print("Кадры готовы.")

def make_audio(path, duration):
    sr = 44100
    n = int(sr * duration)
    t = np.arange(n) / sr
    sig = np.zeros(n, np.float64)
    sig += 0.16 * np.sin(2 * np.pi * 55 * t) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.5 * t))
    sig += 0.08 * np.sin(2 * np.pi * 110 * t + np.sin(2 * np.pi * 0.25 * t))
    for name, st, dur, fn in SCENES:
        if name in ("pug_car", "laser_chase", "space_duel", "beans_text"):
            k = st + 0.2
            while k < st + dur - 0.2:
                m = (t >= k) & (t < k + 0.18)
                tt = t[m] - k
                freq = 2400 - 1800 * (tt / 0.18)
                phase = 2 * np.pi * np.cumsum(freq) / sr
                sig[m] += 0.22 * np.sin(phase) * (1 - tt / 0.18)
                k += 0.45 if name != "space_duel" else 0.3
    for name, st, dur, fn in SCENES[1:]:
        m = (t >= st) & (t < st + 0.4)
        tt = t[m] - st
        freq = 120 * np.exp(-tt * 8) + 35
        phase = 2 * np.pi * np.cumsum(freq) / sr
        sig[m] += 0.5 * np.sin(phase) * np.exp(-tt * 6)
    for name, st, dur, fn in SCENES:
        if name in ("beans_text", "bean_space"):
            for i in range(int(dur / 0.35)):
                k = st + i * 0.35
                m = (t >= k) & (t < k + 0.12)
                tt = t[m] - k
                freq = 500 + 400 * np.sin(tt * 40)
                phase = 2 * np.pi * np.cumsum(freq) / sr
                sig[m] += 0.15 * np.sin(phase) * (1 - tt / 0.12)
    for name, st, dur, fn in SCENES:
        if name == "space_duel":
            k = st + 0.5
            rng = np.random.default_rng(7)
            while k < st + dur:
                m = (t >= k) & (t < k + 0.1)
                sig[m] += 0.2 * rng.standard_normal(m.sum()) * np.exp(-(t[m] - k) * 30)
                k += 0.5
    sig = np.tanh(sig * 1.4) * 0.9
    fade = int(sr * 0.3)
    sig[:fade] *= np.linspace(0, 1, fade)
    sig[-fade:] *= np.linspace(1, 0, fade)
    pcm = (sig * 32000).astype(np.int16)
    with wave.open(path, "w") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    print("Звук готов:", path)

def encode(out_path, audio_path):
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-framerate", str(FPS), "-i", "frames/f_%05d.png",
           "-i", audio_path,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k", "-shortest",
           out_path]
    subprocess.run(cmd, check=True)
    print("Видео собрано:", out_path)

if __name__ == "__main__":
    render_all()
    make_audio("twinslop_audio.wav", TOTAL)
    encode("twinslop_arena_6_3.mp4", "twinslop_audio.wav")
    print("ГОТОВО: twinslop_arena_6_3.mp4")
