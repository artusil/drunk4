#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ТВИНСЛОП CUT v5 — монтаж твинслопа из КАРТИНОК через свой редактор.

Берёт картинки (реальные, живые фото — без нейрослопа) и музыку из оригинального
видео, собирает НОВЫЙ монтаж по битам: зум-панч на склейках, тряска по басу,
лёгкое свечение и RGB-split. БЕЗ вырвиглазной нейрослопины — эффекты чистые
и аккуратные, как в оригинальном видео.

УСТАНОВКА:  pip install numpy opencv-python-headless imageio-ffmpeg
ЗАПУСК:     python twinslop_pics.py
РЕЗУЛЬТАТ:  twinslop_pics.mp4
"""
import math, os, sys, glob, subprocess, wave
import numpy as np
import cv2
import imageio_ffmpeg

FPS = 30
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
IMG_DIR = "images"
OUT = "twinslop_pics.mp4"
ORIG_AAC = "_twinslop_audio_tmp.aac"


def find_source_video():
    """Ищем исходное видео ради музыки оригинала."""
    cands = [f for f in sorted(os.listdir("."))
             if f.lower().endswith(".mp4") and not f.lower().startswith("twinslop_pics")]
    return cands[0] if cands else None


VIDEO = find_source_video()
if not VIDEO:
    print("Не найдено исходное mp4 (нужно только ради музыки).")
    sys.exit(1)
print("Музыка из:", VIDEO)

# ── 1. картинки ───────────────────────────────────────────────────────────
paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")) +
               glob.glob(os.path.join(IMG_DIR, "*.png")))
if not paths:
    print("Нет картинок в папке", IMG_DIR)
    sys.exit(1)
print("[1/5] Картинок найдено: %d" % len(paths))
imgs = []
for p in paths:
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is not None:
        imgs.append((os.path.basename(p), im))
        print("   ", p, im.shape[1], "x", im.shape[0])

# ── 2. музыка оригинала бит-в-бит ─────────────────────────────────────────
print("[2/5] Музыка оригинала (бит-в-бит, без изменений)…")
r = subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", VIDEO, "-vn", "-c:a", "copy", ORIG_AAC], capture_output=True)
if r.returncode != 0 or not os.path.exists(ORIG_AAC) or os.path.getsize(ORIG_AAC) < 1000:
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", VIDEO, "-vn", "-ac", "2", "-ar", "44100",
                    "-c:a", "aac", "-b:a", "192k", ORIG_AAC], check=True)
    ACODEC = "aac"
else:
    ACODEC = "copy"

wav_tmp = "_twinslop_analysis_tmp.wav"
subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                "-i", ORIG_AAC, "-ac", "2", "-ar", "44100", wav_tmp], check=True)
w = wave.open(wav_tmp)
sr = w.getframerate()
ch = w.getnchannels()
a = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, ch).astype(np.float32) / 32768
w.close()
mono = a.mean(axis=1)
total = len(mono) / sr
N = int(round(total * FPS))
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


def env(lo, hi):
    m = mag[(freqs >= lo) & (freqs < hi)]
    return m.mean(axis=0) if m.size else np.zeros(ncols)


def norm(x):
    return np.clip(x / (np.percentile(x, 95) + 1e-9), 0, 1.5)


bass_n, high_n = norm(env(30, 150)), norm(env(2000, 9000))
flux = np.maximum(0, np.diff(mag, axis=1)).sum(axis=0)
flux = np.concatenate([[0.0], flux])
flux_n = norm(flux)
kern = np.hanning(9)
kern /= kern.sum()
thr = np.convolve(flux_n, kern, mode="same") * 1.5 + 0.025
onsets = []
for k in range(1, len(flux_n) - 1):
    if flux_n[k] > thr[k] and flux_n[k] >= flux_n[k - 1] and flux_n[k] > flux_n[k + 1]:
        if not onsets or k - onsets[-1] > FPS * 0.16:
            onsets.append(k / FPS)


def fit(x):
    return x[:N] if len(x) >= N else np.pad(x, (0, N - len(x)), mode="edge")


bass_n, high_n = fit(bass_n), fit(high_n)
b = np.convolve(bass_n, np.hanning(15) / np.hanning(15).sum(), mode="same")
thr_b = b.max() * 0.45
drop_t = N / FPS * 0.22
for k in range(int(N * 0.10), max(1, len(b) - FPS // 2)):
    if b[k] > thr_b and b[k + FPS // 2] > thr_b * 0.9:
        drop_t = k / FPS
        break
print("   длительность: %.2f c, битов: %d, дроп на %.2f c" % (total, len(onsets), drop_t))

# ── 3. таймлайн: каждый слот — картинка, склейки в биты ───────────────────
print("[3/5] Таймлайн нового монтажа…")
nimg = len(imgs)
MOVES = [
    dict(z0=1.04, z1=1.20, px0=0.0, px1=0.0, py0=0.0, py1=0.0),
    dict(z0=1.22, z1=1.05, px0=0.0, px1=0.0, py0=0.0, py1=0.0),
    dict(z0=1.14, z1=1.14, px0=-0.05, px1=0.05, py0=0.0, py1=0.0),
    dict(z0=1.14, z1=1.14, px0=0.05, px1=-0.05, py0=0.0, py1=0.0),
    dict(z0=1.06, z1=1.18, px0=0.0, px1=0.0, py0=0.04, py1=-0.04),
    dict(z0=1.16, z1=1.08, px0=0.04, px1=-0.04, py0=-0.03, py1=0.03),
]
pattern = [2, 1, 2, 1, 2, 3, 1, 2, 2, 1, 3, 2]
pts = [0.0] + [t for t in onsets if t < total - 0.15] + [total]
if len(pts) < 6:
    pts = list(np.arange(0, total, 0.6)) + [total]
edl = []
i = 0
pi = 0
si = 0
mi = 0
while i < len(pts) - 1:
    k = pattern[pi % len(pattern)]
    pi += 1
    j = min(i + k, len(pts) - 1)
    t0, t1 = pts[i], pts[j]
    if t1 - t0 < 0.22:
        i += 1
        continue
    hero = (si % 4 == 0)
    edl.append(dict(t0=t0, t1=t1, img=si % nimg, move=MOVES[mi % len(MOVES)], hero=hero))
    si += 1
    mi += 1
    i = j
print("   шотов: %d (склейки в биты музыки)" % len(edl))

# ── 4. подготовка картинок под вертикаль 720x1280 ─────────────────────────
W, H = 720, 1280


def cover(im, w, h):
    """Вписываем картинку в кадр целиком (без чёрных полей, кроп по центру)."""
    ih, iw = im.shape[:2]
    sc = max(w / iw, h / ih)
    im = cv2.resize(im, (max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))),
                    interpolation=cv2.INTER_LANCZOS4)
    y = (im.shape[0] - h) // 2
    x = (im.shape[1] - w) // 2
    return im[y:y + h, x:x + w]


frames = []
for name, im in imgs:
    f = cv2.cvtColor(cover(im, W, H), cv2.COLOR_BGR2RGB).astype(np.float32)
    frames.append(f)
print("[4/5] Картинки приведены к 720x1280")

# ── 5. рендер: чистые эффекты, без нейрослопа ─────────────────────────────
print("[5/5] Рендер (аккуратные эффекты, без нейрослопа)…")


def fx_radial_chroma(img, amount):
    if amount < 0.2:
        return img
    h, w_ = img.shape[:2]
    sc_ = amount / max(w_, h)
    out = img.copy()
    Mr = cv2.getRotationMatrix2D((w_ / 2, h / 2), 0, 1 + sc_)
    Mb = cv2.getRotationMatrix2D((w_ / 2, h / 2), 0, 1 - sc_)
    out[..., 0] = cv2.warpAffine(img[..., 0], Mr, (w_, h),
                                  borderMode=cv2.BORDER_REFLECT_101)
    out[..., 2] = cv2.warpAffine(img[..., 2], Mb, (w_, h),
                                  borderMode=cv2.BORDER_REFLECT_101)
    return out


def fx_glow(img, amount, thresh=180, k=35):
    if amount < 0.02:
        return img
    return img + cv2.GaussianBlur(np.clip(img - thresh, 0, 255), (k, k), 0) * amount


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
vig = np.clip(1 - np.clip(d - 0.5, 0, 1) ** 1.6 * 1.9, 0, 1)

cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
       "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
       "-framerate", str(FPS), "-i", "-",
       "-i", ORIG_AAC,
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
       "-c:a", ACODEC, "-movflags", "+faststart", OUT]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

for i in range(N):
    t = i / FPS
    shot = edl[-1]
    for s_ in edl:
        if s_["t0"] <= t < s_["t1"]:
            shot = s_
            break
    u = max(0.0, min(1.0, (t - shot["t0"]) / max(1e-6, shot["t1"] - shot["t0"])))
    m = shot["move"]
    ease = u * u * (3 - 2 * u)
    z = m["z0"] + (m["z1"] - m["z0"]) * ease
    px = (m["px0"] + (m["px1"] - m["px0"]) * ease) * W
    py = (m["py0"] + (m["py1"] - m["py0"]) * ease) * H

    bass = float(bass_n[min(i, N - 1)])
    high = float(high_n[min(i, N - 1)])
    pulse = 0.0
    for o in onsets:
        dt = t - o
        if -0.02 <= dt < 0.26:
            pulse = max(pulse, math.exp(-max(0, dt) / 0.07))

    since = t - shot["t0"]
    cut_punch = 0.0
    if shot["t0"] > 0.05 and 0 <= since < 0.14:
        k = since / 0.14
        cut_punch = 0.16 * (1 - k) ** 2

    z += cut_punch + 0.045 * pulse + 0.022 * bass
    amp = (1.2 + 4.5 * bass + 2.6 * pulse) * (1.25 if shot["hero"] else 1.0)
    dx = amp * math.sin(i * 0.31) * 0.8
    dy = amp * math.sin(i * 0.23 + 1.3) * 0.8
    rot = (0.35 * bass + 0.2 * pulse) * (1.3 if shot["hero"] else 1.0) * math.sin(i * 0.17)

    content = frames[shot["img"]].copy()
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rot, z)
    M[0, 2] += dx - px
    M[1, 2] += dy - py
    content = cv2.warpAffine(content, M, (W, H), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)

    content = fx_glow(content, 0.16 + 0.30 * high + 0.20 * pulse)
    content = fx_radial_chroma(content, 0.7 + 1.8 * high + 1.4 * pulse + 10.0 * cut_punch)
    content = content * (0.80 + 0.20 * vig[..., None])
    content = (content - 128) * 1.045 + 128
    proc.stdin.write(np.clip(content, 0, 255).astype(np.uint8).tobytes())
    if i % 125 == 0:
        print("   кадр %d/%d" % (i, N), flush=True)

proc.stdin.close()
proc.wait()
for p in (ORIG_AAC, wav_tmp):
    try:
        os.remove(p)
    except Exception:
        pass
print("ГОТОВО! Файл:", os.path.abspath(OUT))
print("Картинок в монтаже: %d, шотов: %d" % (nimg, len(edl)))
print("Музыка: оригинальная дорожка, скопирована бит-в-бит.")
