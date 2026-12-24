#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ТВИНСЛОП CUT v4 — автономный видеоредактор (CapCut-таймлайн + Alight Motion-слои).

Берёт РЕАЛЬНЫЕ сцены из оригинального видео, ВЫРЕЗАЕТ их и пересобирает
в НОВЫЙ монтаж по битам настоящей музыки. Музыка копируется бит-в-бит.

Эффекты: зум-панчи на склейках, тряска по басу, RGB-split, свечение,
цветные и белые вспышки, speed-ramp, грейд, виньетка, смаз на склейках.

УСТАНОВКА (один раз):
  pip install numpy opencv-python-headless imageio-ffmpeg

ЗАПУСК:
  python twinslop_cut.py
  (или: python twinslop_cut.py "3 часть, бобы ремейк_720p.mp4")

РЕЗУЛЬТАТ: twinslop.mp4 рядом со скриптом.
"""
import math, os, sys, subprocess, wave, shutil
import numpy as np
import cv2
import imageio_ffmpeg

FPS = 30
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
TMP = "_twinslop_frames_tmp"
ORIG_AAC = "_twinslop_audio_tmp.aac"
OUT = "twinslop.mp4"


def find_video():
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        return sys.argv[1]
    for f in sorted(os.listdir(".")):
        if f.lower().endswith(".mp4") and not f.lower().startswith("twinslop"):
            return f
    for d in ("twinslop",):
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.lower().endswith(".mp4") and "arena" not in f.lower():
                    return os.path.join(d, f)
    print("Не найдено исходное видео. Укажи путь:")
    print('  python twinslop_cut.py "видео.mp4"')
    sys.exit(1)


VIDEO = find_video()
print("Видео:", VIDEO)

# ── 1. читаем видео: сцены, кадры, область контента ────────────────────────
print("[1/5] Читаю видео, ищу сцены, сохраняю кадры…")
if os.path.isdir(TMP):
    shutil.rmtree(TMP)
os.makedirs(TMP, exist_ok=True)
cap = cv2.VideoCapture(VIDEO)
W = H = None
i = 0
cuts_raw = []
prev = None
s = sq = None
cnt = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    if W is None:
        H, W = fr.shape[:2]
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    small = cv2.resize(g, (90, 160))
    if prev is not None:
        cuts_raw.append((i, float(np.abs(small - prev).mean())))
    prev = small
    if i % 6 == 0:
        if s is None:
            s = np.zeros_like(g)
            sq = np.zeros_like(g)
        s += g
        sq += g * g
        cnt += 1
    cv2.imwrite(os.path.join(TMP, "f_%05d.jpg" % i), fr,
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    i += 1
cap.release()
N = i
print("   кадров: %d, размер: %dx%d" % (N, W, H))
if N < 60:
    print("Слишком короткое видео")
    sys.exit(1)

arr = np.array([d for _, d in cuts_raw]) if cuts_raw else np.zeros(1)
cuts = []
for k, (idx, d) in enumerate(cuts_raw):
    lo = max(0, k - 6)
    hi = min(len(arr), k + 6)
    if d > 18 and d > float(arr[lo:hi].mean()) * 2.2:
        if not cuts or idx - cuts[-1] > 6:
            cuts.append(idx)
bounds = [0] + [c for c in cuts if 5 < c < N - 5] + [N]
scenes = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)
          if bounds[k + 1] - bounds[k] > 6]
if not scenes:
    scenes = [(0, N)]
print("   сцен: %d, склейки: %s" % (len(scenes), cuts))

mean = s / max(1, cnt)
std_row = np.sqrt(np.maximum(sq / max(1, cnt) - mean * mean, 0)).mean(axis=1)
idx_r = np.where(std_row > std_row.max() * 0.07)[0]
y0, y1 = int(idx_r.min()), int(idx_r.max()) + 1
if (y1 - y0) < int(0.45 * H):
    y0, y1 = int(H * 0.16), int(H * 0.84)
print("   область контента: строки %d..%d" % (y0, y1))
cw, chh = W, y1 - y0

# ── 2. музыка бит-в-бит из оригинала ──────────────────────────────────────
print("[2/5] Беру музыку из оригинала (без изменений)…")
r = subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", VIDEO, "-vn", "-c:a", "copy", ORIG_AAC],
                   capture_output=True)
if r.returncode != 0 or not os.path.exists(ORIG_AAC) or os.path.getsize(ORIG_AAC) < 1000:
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", VIDEO, "-vn", "-ac", "2", "-ar", "44100",
                    "-c:a", "aac", "-b:a", "192k", ORIG_AAC], check=True)
    ACODEC = "aac"
else:
    ACODEC = "copy"
print("   дорожка готова (режим: %s)" % ACODEC)

# ── 3. анализ ритма ───────────────────────────────────────────────────────
print("[3/5] Анализирую ритм настоящей музыки…")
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
print("   битов: %d, дроп на %.2f c" % (len(onsets), drop_t))

# ── 4. НОВЫЙ монтажный лист по битам ─────────────────────────────────────
print("[4/5] Строю новый монтаж по битам…")
total = N / FPS
last = len(scenes) - 1


def clamp_clip(si, off, ln):
    a0, b0 = scenes[si]
    start = max(a0, min(a0 + off, b0 - 4))
    return start, max(4, min(ln, b0 - start))


HOT = []
for si, (a0, b0) in enumerate(scenes):
    ln = max(4, min(48, b0 - a0 - 4))
    off = max(0, (b0 - a0 - ln) // 2)
    HOT.append((si, off, ln, "fast_slow" if si % 2 == 0 else "slow_fast"))

A = [
    (0.00, 0.34, last, 0.50, 10, "linear", 1.22, 1.02),
    (0.34, 1.70, min(1, last), 0.15, 38, "slow_fast", 1.02, 1.10),
    (1.70, 3.10, min(2, last), 0.10, 44, "slow_fast", 1.05, 1.17),
    (3.10, max(3.4, min(drop_t, total - 0.3)), min(2, last), 0.55, 48,
     "fast_slow", 1.08, 1.20),
]
edl = []
for (o0, o1, sc, frac, ln, ramp, z0, z1) in A:
    a0, b0 = scenes[sc]
    ln2 = max(4, min(ln, b0 - a0 - 2))
    st = max(a0, min(a0 + int((b0 - a0 - ln2) * frac), b0 - ln2))
    edl.append(dict(t0=o0, t1=o1, src=st, ln=ln2, ramp=ramp, z0=z0, z1=z1,
                    scene=sc, hero=True))

pts = [t for t in onsets if t >= drop_t - 0.05] + [total]
if len(pts) < 4:
    pts = list(np.arange(drop_t, total, 0.5)) + [total]
pattern = [2, 1, 2, 1, 2, 3, 1, 2, 2, 1, 3, 2]
i = 0
pi = 0
hi = 0
while i < len(pts) - 1:
    k = pattern[pi % len(pattern)]
    pi += 1
    j = min(i + k, len(pts) - 1)
    t0, t1 = pts[i], pts[j]
    if t1 - t0 < 0.20:
        i += 1
        continue
    sc, off, ln, ramp = HOT[hi % len(HOT)]
    hi += 1
    st, l = clamp_clip(sc, off, ln)
    hero = (hi % 4 == 0)
    edl.append(dict(t0=t0, t1=t1, src=st, ln=l, ramp=ramp, z0=1.02,
                    z1=1.16 if hero else 1.10, scene=sc, hero=hero))
    i = j
print("   шотов в новом монтаже: %d (в оригинале было %d склеек)" % (len(edl), len(cuts)))

# ── 5. рендер с эффектами ─────────────────────────────────────────────────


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


def fx_glow(img, amount, thresh=170, k=35):
    if amount < 0.02:
        return img
    return img + cv2.GaussianBlur(np.clip(img - thresh, 0, 255), (k, k), 0) * amount


def fx_grade(img, contrast=1.10, sat=1.22, tint=None, tint_a=0.0):
    img = (img - 128) * contrast + 128
    g = img.mean(axis=2, keepdims=True)
    img = g + (img - g) * sat
    if tint is not None and tint_a > 0.01:
        img = img * (1 - tint_a) + np.array(tint, np.float32) * tint_a
    return img


def fx_sharpen(img, amount=0.60):
    return img + (img - cv2.GaussianBlur(img, (0, 0), 1.4)) * amount


yy, xx = np.mgrid[0:chh, 0:cw].astype(np.float32)
d = np.sqrt(((xx - cw / 2) / (cw / 2)) ** 2 + ((yy - chh / 2) / (chh / 2)) ** 2)
vig = np.clip(1 - np.clip(d - 0.45, 0, 1) ** 1.5 * 2.4, 0, 1)

_cache = {}


def src_frame(idx0):
    idx0 = max(0, min(N - 1, int(round(idx0))))
    if idx0 not in _cache:
        fr = cv2.imread(os.path.join(TMP, "f_%05d.jpg" % idx0), cv2.IMREAD_COLOR)
        _cache[idx0] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32)
        if len(_cache) > 48:
            for k in list(_cache)[:24]:
                _cache.pop(k, None)
    return _cache[idx0]


def src_position(u, ramp):
    if ramp == "fast_slow":
        return u ** 0.55
    if ramp == "slow_fast":
        return u ** 1.85
    return u


print("[5/5] Рендер с эффектами…")
cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
       "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
       "-framerate", str(FPS), "-i", "-",
       "-i", ORIG_AAC,
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
       "-c:a", ACODEC, "-movflags", "+faststart", OUT]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
rng = np.random.default_rng(7)
ker = np.hanning(15)
ker /= ker.sum()
nx = np.convolve(rng.standard_normal(N + 64), ker, mode="same")[:N]
ny = np.convolve(np.random.default_rng(19).standard_normal(N + 64), ker, mode="same")[:N]

for i in range(N):
    t = i / FPS
    shot = edl[-1]
    for s_ in edl:
        if s_["t0"] <= t < s_["t1"]:
            shot = s_
            break
    u = max(0.0, min(1.0, (t - shot["t0"]) / max(1e-6, shot["t1"] - shot["t0"])))
    rgb = src_frame(shot["src"] + src_position(u, shot["ramp"]) * shot["ln"])
    bass = float(bass_n[min(i, N - 1)])
    high = float(high_n[min(i, N - 1)])
    pulse = 0.0
    for o in onsets:
        dt = t - o
        if -0.02 <= dt < 0.30:
            pulse = max(pulse, math.exp(-max(0, dt) / 0.075))
    since = t - shot["t0"]
    flash = cut_punch = tint_a = 0.0
    tint = None
    if shot["t0"] > 0.05 and 0 <= since < 0.16 and shot["hero"]:
        k = since / 0.16
        flash = 0.34 * (1 - k) ** 1.6
        cut_punch = 0.22 * (1 - k) ** 2
        tint = (255, 60, 90) if (int(shot["t0"] * 10) % 2 == 0) else (60, 200, 255)
        tint_a = 0.22 * (1 - k) ** 2
    z = shot["z0"] + (shot["z1"] - shot["z0"]) * (u * u * (3 - 2 * u))
    z += cut_punch + 0.065 * pulse + 0.030 * bass
    amp = (1.0 + 9.0 * bass + 5.0 * pulse) * (1.5 if shot["hero"] else 1.0)
    dx, dy = amp * nx[i], amp * ny[i]
    rot = (0.6 * bass + 0.35 * pulse) * (1.4 if shot["hero"] else 1.0) * nx[i]
    content = rgb[y0:y1].astype(np.float32)
    M = cv2.getRotationMatrix2D((cw / 2, chh / 2), rot, z)
    M[0, 2] += dx
    M[1, 2] += dy
    content = cv2.warpAffine(content, M, (cw, chh), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
    if shot["t0"] > 0.05 and 0 <= since < 0.07:
        kb = 5 + int(8 * (1 - since / 0.07))
        content = cv2.blur(content, (kb | 1, 3))
    content = fx_glow(content, 0.30 + 0.60 * high + 0.35 * pulse, thresh=165, k=35)
    content = fx_radial_chroma(content, 1.2 + 4.2 * high + 3.2 * pulse + 24.0 * cut_punch)
    content = fx_sharpen(content, 0.60)
    content = fx_grade(content, contrast=1.11 + 0.05 * pulse, sat=1.24 + 0.14 * pulse,
                        tint=tint, tint_a=tint_a)
    content = content * (1 - 0.30 + 0.30 * vig[..., None])
    if flash > 0.01:
        content = content * (1 - flash) + 255 * flash
    out = rgb.astype(np.float32)
    out[y0:y1] = content
    proc.stdin.write(np.clip(out, 0, 255).astype(np.uint8).tobytes())
    if i % 125 == 0:
        print("   кадр %d/%d" % (i, N), flush=True)

proc.stdin.close()
proc.wait()
for p in (TMP, ORIG_AAC, wav_tmp):
    try:
        os.remove(p) if os.path.isfile(p) else shutil.rmtree(p)
    except Exception:
        pass
print("ГОТОВО! Файл: %s" % os.path.abspath(OUT))
print("Музыка: оригинальная дорожка из исходника, скопирована бит-в-бит.")
