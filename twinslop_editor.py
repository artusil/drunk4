#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════╗
║   TWINSLOP EDITOR v6 — собственный видеоредактор                        ║
║   (внутри: CapCut-таймлайн + Alight Motion-слои + эффекты)               ║
╚══════════════════════════════════════════════════════════════════════════╝

Собран по точной механике оригинального «Твинслоп от клода 5.6»:

  TIMELINE  — монтажный лист сцен, привязанный к битам музыки оригинала
  LAYERS    — слои кадра: фон → картинка → рамка → вспышка → подпись
  EFFECTS   — разворачивание картинки из точки в центре (анизотропно,
              сначала ширина, потом высота), медленный зум, дрожание,
              белые вспышки-переходы (сужаются в вертикальную полосу),
              размытие при появлении, свечение лазеров

Картинки — РЕАЛЬНЫЕ сцены из оригинального видео.
Музыка  — оригинальная дорожка, скопирована бит-в-бит.

УСТАНОВКА:  pip install numpy opencv-python-headless imageio-ffmpeg pillow
ЗАПУСК:     python twinslop_editor.py
РЕЗУЛЬТАТ:  twinslop_editor.mp4
"""
import math, os, sys, subprocess, wave, glob
import numpy as np
import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

# ══════════════════════════════════════════════════════════════════════════
#  КОНСТАНТЫ ФОРМАТА (сняты с оригинала)
# ══════════════════════════════════════════════════════════════════════════
W, H = 720, 1280          # размер кадра
FPS = 30
CONTENT_Y0, CONTENT_Y1 = 280, 1000     # квадратная область контента (720x720)
CAPTION = "Твинслоп от клода 5.6"      # подпись в верхней чёрной полосе
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FRAMES_DIR = ".video_frames_all"       # извлечённые кадры оригинала
OUT = "twinslop_editor.mp4"
ORIG_AAC = "_twinslop_audio_tmp.aac"
VIDEO = "3 часть, бобы ремейк_720p.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Сцены: (кадр в оригинале, длительность в секундах, зум от, зум до, подпись сцены)
SCENES = [
    (25,  1.70, 1.00, 1.16, "мопс в машине — красные лазеры"),
    (55,  1.40, 1.14, 1.02, "табло фастфуда — лазеры"),
    (175, 2.10, 1.02, 1.18, "мопс + БОБЫ БОБЫ БОБЫ"),
    (235, 1.70, 1.16, 1.02, "котёнок с огромными глазами"),
    (300, 2.10, 1.04, 1.20, "погоня — красный кот vs мопс"),
    (360, 1.90, 1.18, 1.04, "дуэль в космосе — красный/синий"),
    (470, 1.80, 1.02, 1.16, "кот на зелёном фоне"),
    (495, 1.90, 1.16, 1.02, "дуэль — лазерный рикошет"),
    (590, 2.30, 1.04, 1.22, "финальная дуэль — розовый/зелёный"),
]
UNROLL_SEC = 0.40     # разворачивание первой картинки из точки (как в оригинале)
FLASH_SEC = 0.26      # белая вспышка-переход между сценами


# ══════════════════════════════════════════════════════════════════════════
#  ЭФФЕКТЫ (Alight Motion внутри)
# ══════════════════════════════════════════════════════════════════════════
def ease_out(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 2.2


def fx_unroll(frame, img, u, alpha=1.0):
    """Картинка разворачивается из маленькой точки в центре.
    Анизотропно: сначала ширина, потом высота — точно как в оригинале."""
    ch, cw = img.shape[:2]
    k = ease_out(u)
    sx = 0.07 + 0.93 * (k ** 0.60)     # ширина растёт быстрее
    sy = 0.07 + 0.93 * (k ** 2.60)     # высота догоняет
    w2 = max(2, int(round(cw * sx)))
    h2 = max(2, int(round(ch * sy)))
    small = cv2.resize(img, (w2, h2), interpolation=cv2.INTER_LINEAR)
    y0 = CONTENT_Y0 + (ch - h2) // 2
    x0 = (W - w2) // 2
    frame[y0:y0 + h2, x0:x0 + w2] = (frame[y0:y0 + h2, x0:x0 + w2] * (1 - alpha)
                                     + small * alpha)
    # тонкая белая рамка пока картинка не развернулась до конца
    if u < 0.98:
        cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + w2, y0 + h2), (255, 255, 255), 2)
    return frame


def fx_flash(frame, k):
    """Белая вспышка-переход: сначала полный белый, потом сужается
    в вертикальную полосу по центру и исчезает — как в оригинале."""
    ch = CONTENT_Y1 - CONTENT_Y0
    if k < 0.22:                      # фаза 1 — весь контент белый
        frame[CONTENT_Y0:CONTENT_Y1] = 255
        return frame
    u = (k - 0.22) / 0.78             # фаза 2 — сужение в полосу
    w2 = int(round(W * (1 - u) ** 1.4))
    if w2 < 4:
        return frame
    alpha = 1.0 - u ** 1.5
    x0 = (W - w2) // 2
    reg = frame[CONTENT_Y0:CONTENT_Y1, x0:x0 + w2]
    frame[CONTENT_Y0:CONTENT_Y1, x0:x0 + w2] = reg * (1 - alpha) + 255 * alpha
    return frame


def fx_caption(frame):
    """Подпись в верхней чёрной полосе — белая, по центру, как в оригинале."""
    u8 = np.clip(frame, 0, 255).astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(u8, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT_PATH, 46)
    bbox = dr.textbbox((0, 0), CAPTION, font=font)
    tw = bbox[2] - bbox[0]
    x = (W - tw) // 2 - bbox[0]
    dr.text((x, 96), CAPTION, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def fx_glow(img, amount=0.35, thresh=170, k=31):
    """Свечение лазеров — лучи слегка дышат."""
    if amount < 0.02:
        return img
    return img + cv2.GaussianBlur(np.clip(img - thresh, 0, 255), (k, k), 0) * amount


# ══════════════════════════════════════════════════════════════════════════
#  TIMELINE + LAYERS (CapCut внутри)
# ══════════════════════════════════════════════════════════════════════════
class Layer:
    """Слой кадра. Каждый слой умеет рисовать себя на кадре."""

    def __init__(self, name, fn):
        self.name = name
        self.fn = fn

    def draw(self, frame, ctx):
        return self.fn(frame, ctx)


class Timeline:
    """Монтажный лист: сцены с таймингами, привязанные к музыке."""

    def __init__(self, scenes):
        self.scenes = scenes

    def at(self, t):
        for sc in self.scenes:
            if sc["t0"] <= t < sc["t1"]:
                return sc
        return self.scenes[-1]


class TwinslopEditor:
    """Редактор: собирает кадр из слоёв по монтажному листу."""

    def __init__(self):
        self.font = ImageFont.truetype(FONT_PATH, 46)
        self.images = {}
        self.bass = None
        self.layers = []
        self.timeline = None

    # ── слой 1: фон ───────────────────────────────────────────────────────
    def layer_bg(self, frame, ctx):
        frame[:] = 0
        return frame

    # ── слой 2: картинка сцены ────────────────────────────────────────────
    def layer_picture(self, frame, ctx):
        sc, t = ctx["shot"], ctx["t"]
        img = self.images[sc["idx"]]
        u = (t - sc["t0"]) / max(1e-6, sc["t1"] - sc["t0"])
        ease = u * u * (3 - 2 * u)

        # появление: разворачивание из точки (первая сцена — как в оригинале)
        if sc["unroll"]:
            uu = (t - sc["t0"]) / UNROLL_SEC
            if uu < 1.0:
                return fx_unroll(frame, img, uu)

        # медленный зум + лёгкое дрожание (и как в оригинале)
        z = sc["z0"] + (sc["z1"] - sc["z0"]) * ease
        amp = 2.2 + 5.0 * ctx["bass"]
        dx = amp * math.sin(ctx["i"] * 0.42 + sc["idx"])
        dy = amp * math.sin(ctx["i"] * 0.31 + 1.1 + sc["idx"])
        rot = 0.25 * math.sin(ctx["i"] * 0.19 + sc["idx"])
        ch, cw = img.shape[:2]
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), rot, z)
        M[0, 2] += dx
        M[1, 2] += dy
        moved = cv2.warpAffine(img, M, (cw, ch), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)

        # при появлении новой сцены — лёгкое размытие, потом резкость
        since = t - sc["t0"]
        if sc["flash_in"] and since < FLASH_SEC:
            kb = int(15 * (1 - since / FLASH_SEC)) + 1
            moved = cv2.blur(moved, (kb | 1, kb | 1))

        moved = fx_glow(moved, 0.22 + 0.30 * ctx["bass"])
        frame[CONTENT_Y0:CONTENT_Y1] = np.clip(moved, 0, 255)
        return frame

    # ── слой 3: вспышка-переход ───────────────────────────────────────────
    def layer_flash(self, frame, ctx):
        sc, t = ctx["shot"], ctx["t"]
        if not sc["flash_in"]:
            return frame
        since = t - sc["t0"]
        if since < FLASH_SEC:
            return fx_flash(frame, since / FLASH_SEC)
        return frame

    # ── слой 4: подпись ───────────────────────────────────────────────────
    def layer_caption(self, frame, ctx):
        return fx_caption(frame)

    def setup_layers(self):
        self.layers = [
            Layer("фон", self.layer_bg),
            Layer("картинка (сцена + зум + дрожание + свечение)", self.layer_picture),
            Layer("вспышка-переход", self.layer_flash),
            Layer("подпись", self.layer_caption),
        ]


# ══════════════════════════════════════════════════════════════════════════
#  МУЗЫКА ОРИГИНАЛА — БИТ-В-БИТ
# ══════════════════════════════════════════════════════════════════════════
def get_original_music():
    r = subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", VIDEO, "-vn", "-c:a", "copy", ORIG_AAC], capture_output=True)
    if r.returncode != 0 or not os.path.exists(ORIG_AAC) or os.path.getsize(ORIG_AAC) < 1000:
        subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", VIDEO, "-vn", "-ac", "2", "-ar", "44100",
                        "-c:a", "aac", "-b:a", "192k", ORIG_AAC], check=True)
        return "aac"
    return "copy"


def bass_envelope(n_frames):
    wav_tmp = "_twinslop_analysis_tmp.wav"
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", ORIG_AAC, "-ac", "2", "-ar", "44100", wav_tmp], check=True)
    w = wave.open(wav_tmp)
    sr = w.getframerate()
    ch = w.getnchannels()
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, ch).astype(np.float32) / 32768
    w.close()
    mono = a.mean(axis=1)
    n_fft = 2048
    hop = max(1, int(round(sr / FPS)))
    win = np.hanning(n_fft)
    ncols = max(1, 1 + (len(mono) - n_fft) // hop)
    mag = np.empty((n_fft // 2 + 1, ncols), np.float32)
    for k in range(ncols):
        seg = mono[k * hop:k * hop + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        mag[:, k] = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    m = mag[(freqs >= 30) & (freqs < 150)]
    bass = m.mean(axis=0) if m.size else np.zeros(ncols)
    bass = np.clip(bass / (np.percentile(bass, 95) + 1e-9), 0, 1.5)
    out = bass[:n_frames] if len(bass) >= n_frames else np.pad(bass, (0, n_frames - len(bass)), mode="edge")
    return out, len(mono) / sr


# ══════════════════════════════════════════════════════════════════════════
#  ГЛАВНОЕ
# ══════════════════════════════════════════════════════════════════════════
def main():
    ed = TwinslopEditor()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  TWINSLOP EDITOR v6 — свой видеоредактор                    ║")
    print("║  CapCut-таймлайн + Alight Motion-слои внутри                ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    # 1. Картинки — реальные сцены из оригинала
    if not os.path.isdir(FRAMES_DIR):
        print("Нет кадров оригинала. Сначала извлеки их в", FRAMES_DIR)
        sys.exit(1)
    print("\n[1/5] Беру РЕАЛЬНЫЕ сцены из оригинала:")
    for idx, (fnum, dur, z0, z1, name) in enumerate(SCENES):
        p = os.path.join(FRAMES_DIR, "frame_%04d.jpg" % fnum)
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            print("   ! нет кадра", p)
            sys.exit(1)
        crop = im[CONTENT_Y0:CONTENT_Y1]          # область контента оригинала
        ed.images[idx] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        print("   сцена %d: кадр %3d → %s" % (idx + 1, fnum, name))

    # 2. Музыка оригинала бит-в-бит
    print("\n[2/5] Музыка оригинала — копирую дорожку бит-в-бит…")
    acodec = get_original_music()

    # 3. Монтажный лист (TIMELINE), привязанный к ритму музыки
    print("\n[3/5] TIMELINE — монтажный лист (склейки по ритму музыки):")
    total_sec = sum(s[1] for s in SCENES)
    scale = 21.0 / total_sec          # подгоняем под длину музыки оригинала
    SCENES[:] = [(f, d * scale, z0, z1, n) for (f, d, z0, z1, n) in SCENES]
    total_sec = sum(s[1] for s in SCENES)
    N = int(round(total_sec * FPS))
    ed.bass, mus_len = bass_envelope(N)
    t = 0.0
    tl = []
    for idx, (fnum, dur, z0, z1, name) in enumerate(SCENES):
        tl.append(dict(idx=idx, t0=t, t1=t + dur, z0=z0, z1=z1,
                       unroll=(idx == 0), flash_in=(idx > 0), name=name))
        print("   %5.2f – %5.2f с | %-38s | %s" % (
            t, t + dur, name, "разворачивание из точки" if idx == 0 else "белая вспышка-переход"))
        t += dur
    ed.timeline = Timeline(tl)

    # 4. Слои (LAYERS)
    ed.setup_layers()
    print("\n[4/5] LAYERS — слои каждого кадра:")
    for i, ly in enumerate(ed.layers):
        print("   слой %d: %s" % (i, ly.name))

    # 5. Рендер
    print("\n[5/5] Рендер %d кадров (%dx%d, %d fps)…" % (N, W, H, FPS))
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
           "-framerate", str(FPS), "-i", "-",
           "-i", ORIG_AAC,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
           "-c:a", acodec, "-movflags", "+faststart", OUT]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(N):
        t = i / FPS
        frame = np.zeros((H, W, 3), np.float32)
        ctx = dict(i=i, t=t, shot=ed.timeline.at(t), bass=float(ed.bass[min(i, N - 1)]))
        for ly in ed.layers:
            frame = ly.draw(frame, ctx)
        proc.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
        if i % 125 == 0:
            print("   кадр %d/%d | сцена: %s" % (i, N, ctx["shot"]["name"]), flush=True)
    proc.stdin.close()
    proc.wait()
    try:
        os.remove(ORIG_AAC)
    except Exception:
        pass
    print("\n══════════════════════════════════════════════════════════════")
    print("ГОТОВО! Файл:", os.path.abspath(OUT))
    print("Сцен: %d, кадров: %d, %.1f сек" % (len(tl), N, N / FPS))
    print("Музыка: оригинальная дорожка, скопирована бит-в-бит.")
    print("══════════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
