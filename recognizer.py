#!/usr/bin/env python3
"""
ydk_from_screenshot: turn a Yu-Gi-Oh deck-construction screenshot into a .ydk deck file.

Closed-set matching: every card on screen is compared against a folder of known card
images (the ones the game itself ships). No network, no model, numpy + Pillow (+ scipy).

Usage
  python3 recognizer.py --index <card_image_folder> --image <screenshot.png> --out deck.ydk
  python3 recognizer.py --index <card_image_folder> --selftest 30      # synthetic accuracy check

Outputs
  <out>                 .ydk deck file, one 8-digit password per line (#main / #extra / !side)
  <out>.report.txt      every cell with its match, score and margin; uncertain cells listed
  <out>.debug.png       the screenshot with recognised cards drawn on it

Card image folder: files named by the card password, e.g. ad_89631139.webp or 89631139.png.
"""

import argparse
import hashlib
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------- constants
AX0, AX1 = 0.055, 0.945    # artwork window, fractions of the card face
AY0, AY1 = 0.135, 0.675
AW, AH = 16, 16            # descriptor size
MIN_SCORE = 0.34           # floor for a confident match
MIN_MARGIN = 0.035         # top1 - top2 gap required to call it confident
GREY_W = 0.55              # weight of the grey art layout against the colour layout
OCCUPIED = 0.58            # below this the slot is treated as empty
OK_SCORE = 0.55            # a slot at or above this is a confident card
LOW_SCORE = 0.45           # between this and OK_SCORE the card is reported, not used
HUE_GATE = 34.0            # degrees of frame-colour difference allowed
EXT = ('.webp', '.jpg', '.jpeg', '.png')
ZONES = ['main', 'side', 'fusion']


# ---------------------------------------------------------------- helpers
def password_of(path):
    """8-digit password from a filename such as ad_89631139.webp or 89631139.png.
    Set-code files (lon074.jpg) are skipped: they are not password-named."""
    stem = os.path.splitext(os.path.basename(path))[0]
    digits = ''.join(ch for ch in stem if ch.isdigit())
    if not digits:
        return None
    if stem.lower().startswith('ad_'):
        return digits.zfill(8)
    return digits if len(digits) == 8 else None


def frame_hue(im):
    w, h = im.size
    strip = np.asarray(im.convert('RGB').crop(
        (int(w * 0.15), int(h * 0.02), int(w * 0.85), int(h * 0.075))), np.float32)
    r, g, b = strip[..., 0] / 255.0, strip[..., 1] / 255.0, strip[..., 2] / 255.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn + 1e-6
    hue = np.where(mx == r, ((g - b) / d) % 6,
                   np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    return float(np.median(hue))


def art_desc(im):
    """Zero-mean, unit-norm low-frequency descriptor of the artwork window.

    Deck-screen thumbnails are about 80 px wide and JPEG-compressed, so the high
    frequencies that separate two card arts are gone; a coarse grey layout of the
    artwork window survives that and still tells different arts apart."""
    w, h = im.size
    box = (int(w * AX0), int(h * AY0), int(w * AX1), int(h * AY1))
    g = im.convert('L').crop(box).resize((AW, AH), Image.LANCZOS)
    v = np.asarray(g, np.float32).reshape(-1)
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


def colour_desc(im):
    """Coarse colour layout of the artwork window, used to shortlist candidates."""
    w, h = im.size
    box = (int(w * AX0), int(h * AY0), int(w * AX1), int(h * AY1))
    a = np.asarray(im.convert('RGB').crop(box).resize((6, 6), Image.BILINEAR), np.float32) / 255.0
    v = a.reshape(-1)
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


def cluster(vals, tol):
    vals = sorted(vals)
    out = []
    for v in vals:
        if out and abs(v - out[-1][-1]) <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [int(round(np.mean(g))) for g in out]


def frame_mask(rgb):
    """Card frames are bright, saturated tan / green / magenta / blue. Brick walls and stone
    panels are duller, so the saturation and brightness floors keep them out."""
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    sat = (mx - mn) / np.maximum(mx, 1)
    tan = (R > 118) & (R - B > 30) & (R - G > 14) & (G > 60) & (G < 180)
    green = (G > 88) & (G - R > 20) & (G - B > 5) & (R < 145)
    magenta = (R > 100) & (B > 88) & (np.abs(R.astype(int) - B.astype(int)) < 62) & (R - G > 24) & (B - G > 18)
    blue = (B > 112) & (B - R > 26) & (B - G > 10)
    return (tan | green | magenta | blue) & (sat > 0.26) & (mx > 95)


def components(mask):
    """Bounding boxes of 8-connected regions.

    scipy is used when it is there. On a phone it is not, and a per-pixel flood fill in Python
    over a 1080x486 mask takes tens of seconds, so the fallback works on horizontal runs
    instead: one union-find step per run rather than per pixel.
    """
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        boxes = []
        for sl in ndimage.find_objects(lab):
            if sl is None:
                continue
            boxes.append((sl[1].start, sl[0].start, sl[1].stop - sl[1].start, sl[0].stop - sl[0].start))
        return boxes
    except ImportError:
        pass
    return _components_runs(mask)


def _components_runs(mask):
    h, w = mask.shape
    parent = []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    runs = []            # (y, x0, x1) inclusive
    row_runs = []        # per row: list of run ids
    for y in range(h):
        row = mask[y]
        ids = []
        if row.any():
            idx = np.flatnonzero(np.diff(np.concatenate(([0], row.view(np.int8), [0]))))
            starts, ends = idx[0::2], idx[1::2] - 1
            prev = row_runs[-1] if row_runs else []
            for x0, x1 in zip(starts, ends):
                rid = len(runs)
                runs.append((y, int(x0), int(x1)))
                parent.append(rid)
                ids.append(rid)
                for pid in prev:
                    py, px0, px1 = runs[pid]
                    if py == y - 1 and px0 <= x1 and px1 >= x0:
                        union(pid, rid)
            row_runs.append(ids)
        else:
            row_runs.append(ids)
    if not runs:
        return []
    groups = {}
    for rid, (y, x0, x1) in enumerate(runs):
        r = find(rid)
        g = groups.get(r)
        if g is None:
            groups[r] = [x0, y, x1, y]
        else:
            if x0 < g[0]:
                g[0] = x0
            if x1 > g[2]:
                g[2] = x1
            g[3] = y
    return [(g[0], g[1], g[2] - g[0] + 1, g[3] - g[1] + 1) for g in groups.values()]


# ---------------------------------------------------------------- index
def face_language(path):
    """Which face set an image belongs to: the Arabic renders are named ad_<password>,
    the English (classic) faces use their set-code name such as lob001."""
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    if stem.startswith('ar_') or stem.startswith('ad_'):
        return 'ar'
    return 'en'


CACHE_DIR = ''

# Bump this whenever the descriptors or the detector's geometry change: the on-disk index
# cache is keyed on the face set and the cell size, so without a salt an app update could
# keep loading a table built by the previous version and quietly score against it.
INDEX_VERSION = 'v7'
INDEX_SIZE = (64, 92)   # the reference table is built once at this size; see bridge.get_index


def _cache_path(cache_dir, sources, cell_w, cell_h):
    """Where the descriptor table for this face set and cell size lives. Building it means
    decoding every reference image, which is the slowest step on a phone, so it is worth
    keeping between runs."""
    cache_dir = cache_dir or CACHE_DIR
    if not cache_dir:
        return ''
    h = hashlib.sha1()
    for _, folder in sources:
        h.update(os.path.abspath(folder).encode())
        try:
            for name in sorted(os.listdir(folder)):
                st = os.stat(os.path.join(folder, name))
                h.update(name.encode())
                h.update(str(st.st_size).encode())
        except OSError:
            return ''
    h.update(('%s|%dx%d' % (INDEX_VERSION, cell_w, cell_h)).encode())
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError:
        return ''
    return os.path.join(cache_dir, 'index_%s.npz' % h.hexdigest()[:16])


class Index:
    """Union of every face set given: each reference keeps its password and its language,
    so a screenshot may mix Arabic-faced and English-faced cards and each cell is matched
    against all references at once."""

    def __init__(self, sources, cell_w, cell_h, cache_dir=None):
        if isinstance(sources, str):
            sources = [sources]
        self.specs = list(sources)
        self.sources = []
        for spec in sources:
            lang, folder = (spec.split(':', 1) if ':' in spec and not os.path.isdir(spec) else ('', spec))
            if not os.path.isdir(folder):
                raise SystemExit('index folder not found: %s' % folder)
            self.sources.append((lang or '', folder))
        self.folder = self.sources[0][1]
        self.cell = (cell_w, cell_h)
        cache = _cache_path(cache_dir, self.sources, cell_w, cell_h)
        if cache and os.path.exists(cache):
            try:
                z = np.load(cache, allow_pickle=False)
                self.paths = [str(v) for v in z['paths']]
                self.pwd = z['pwd']
                self.lang = z['lang']
                self.desc = z['desc']
                self.col = z['col']
                self.hue = z['hue']
                return
            except Exception:
                pass  # a half-written cache is not fatal, just rebuild it
        self.paths, self.pwd, self.desc, self.col, self.hue, self.lang = [], [], [], [], [], []
        for forced_lang, folder in self.sources:
            for f in sorted(os.listdir(folder)):
                if not f.lower().endswith(EXT):
                    continue
                p = os.path.join(folder, f)
                pw = password_of(p)
                if not pw:
                    continue
                im = Image.open(p).convert('RGB').resize((cell_w, cell_h), Image.LANCZOS)
                self.paths.append(p)
                self.pwd.append(pw)
                self.lang.append(forced_lang or face_language(p))
                self.desc.append(art_desc(im))
                self.col.append(colour_desc(im))
                self.hue.append(frame_hue(im))
        if not self.pwd:
            raise SystemExit('no password-named card images in %s' % ', '.join(f for _, f in self.sources))
        self.pwd = np.array(self.pwd)
        self.lang = np.array(self.lang)
        self.desc = np.stack(self.desc)
        self.col = np.stack(self.col)
        self.hue = np.array(self.hue)
        if cache:
            try:
                for f in os.listdir(os.path.dirname(cache)):
                    if f.startswith('index_') and os.path.join(os.path.dirname(cache), f) != cache:
                        try:
                            os.remove(os.path.join(os.path.dirname(cache), f))
                        except OSError:
                            pass
            except OSError:
                pass
        if cache:
            try:
                tmp = cache + '.tmp'
                np.savez(tmp, paths=np.array(self.paths), pwd=self.pwd, lang=self.lang,
                         desc=self.desc, col=self.col, hue=self.hue)
                os.replace(tmp + '.npz', cache)
            except Exception:
                pass


def save_prebuilt(index, path):
    """Write the descriptor table so the app can ship it instead of building it on a phone."""
    np.savez(path, paths=np.array([os.path.basename(p) for p in index.paths]), pwd=index.pwd,
             lang=index.lang, desc=index.desc, col=index.col, hue=index.hue)


def load_prebuilt(path, folder):
    """An Index from a table made by save_prebuilt: no image decoding at all."""
    z = np.load(path, allow_pickle=False)
    idx = Index.__new__(Index)
    idx.specs = [folder]
    idx.sources = [('', folder)]
    idx.folder = folder
    idx.cell = INDEX_SIZE
    idx.paths = [os.path.join(folder, str(v)) for v in z['paths']]
    idx.pwd, idx.lang = z['pwd'], z['lang']
    idx.desc, idx.col, idx.hue = z['desc'], z['col'], z['hue']
    return idx


FOLDER_FOR_TEMPLATES = ''

_INDEX_CACHE = {}


def get_index(sources, w, h):
    if isinstance(sources, str):
        sources = [sources]
    key = (tuple(os.path.abspath(s) for s in sources), w, h)
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = Index(list(sources), w, h)
    global FOLDER_FOR_TEMPLATES
    FOLDER_FOR_TEMPLATES = _INDEX_CACHE[key].folder
    return _INDEX_CACHE[key]


# ---------------------------------------------------------------- grid detection

def _win_sum(x, w, h):
    """Sum of every w x h window, from a summed-area table (no scipy on a phone)."""
    H, W = x.shape
    c = np.zeros((H + 1, W + 1), np.float64)
    c[1:, 1:] = x.cumsum(0).cumsum(1)
    return c[h:H + 1, w:W + 1] - c[0:H - h + 1, w:W + 1] - c[h:H + 1, 0:W - w + 1] + c[0:H - h + 1, 0:W - w + 1]


def _max_filter(m, ry, rx):
    """Separable maximum filter, for when scipy is not installed."""
    out = m
    for d in range(1, ry + 1):
        out = np.maximum(out, np.maximum(np.roll(m, d, 0), np.roll(m, -d, 0)))
    m2 = out
    for d in range(1, rx + 1):
        out = np.maximum(out, np.maximum(np.roll(m2, d, 1), np.roll(m2, -d, 1)))
    return out


def ncc_map(gray, tpl):
    """Normalised cross-correlation (TM_CCOEFF_NORMED), numpy only.

    scipy is not in the app, so the correlation runs on the FFT numpy already has; the window
    means and variances come from a summed-area table."""
    th, tw = tpl.shape
    H, W = gray.shape
    if th >= H or tw >= W:
        return np.zeros((H, W), np.float32)
    t = tpl - tpl.mean()
    tn = float(np.sqrt((t ** 2).sum())) + 1e-6
    n = float(t.size)
    s1 = _win_sum(gray, tw, th) / n
    s2 = _win_sum(gray * gray, tw, th) / n
    var = np.maximum(s2 - s1 * s1, 1e-6) * n
    fs = (H + th - 1, W + tw - 1)
    F = np.fft.rfft2(gray, s=fs)
    G = np.fft.rfft2(t[::-1, ::-1], s=fs)
    cc = np.fft.irfft2(F * G, s=fs)[th - 1:H, tw - 1:W]
    num = cc - s1 * n * tpl.mean()
    out = np.zeros((H, W), np.float32)
    out[th - 1:H, tw - 1:W] = num / (np.sqrt(var) * tn + 1e-6)
    return out


def sample_templates(folder, w, h, n=6):
    paths = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(EXT)]
    step = max(1, len(paths) // (n * 9))
    out = []
    for p in paths[::step][:n]:
        out.append(np.asarray(Image.open(p).convert('L').resize((w, h), Image.LANCZOS), np.float32))
    return out


def find_cells(img, folder, sizes=None):
    """Find card thumbnails by correlating real card faces over the screenshot."""
    gray = np.asarray(img.convert('L'), np.float32)
    W, H = img.size
    if sizes is None:
        sizes = []
        w = 34.0
        while w < min(W * 0.35, 170):
            sizes.append((int(round(w)), int(round(w * 1.26))))
            w *= 1.15
    scored = []
    for (w, h) in sizes:
        if w < 28 or h < 34 or w >= W or h >= H:
            continue
        resp = None
        for tpl in sample_templates(folder, w, h):
            sc = ncc_map(gray, tpl)
            resp = sc if resp is None else np.maximum(resp, sc)
        resp[: h // 2, :] = -1
        resp[-(h // 2):, :] = -1
        resp[:, : w // 2] = -1
        resp[:, -(w // 2):] = -1
        mx = _max_filter(resp, max(1, int(h * 0.55) // 2), max(1, int(w * 0.55) // 2))
        peaks = np.argwhere((resp >= 0.5) & (resp >= mx - 1e-6))
        if len(peaks) < 6:
            continue
        fit, px, py = lattice_fit(peaks, w, h)
        if fit <= 0:
            continue
        scored.append((fit, w, h, peaks, resp, px, py))
    if not scored:
        return None, None
    top = max(s[0] for s in scored)
    # the true card size is the largest one whose detections still sit on a regular lattice
    cand = [s for s in scored if s[0] >= 0.6 * top]
    fit, w, h, peaks, resp, px, py = max(cand, key=lambda s: s[1])
    cells = [{'x': int(x - w // 2), 'y': int(y - h // 2), 'peak': float(resp[y, x])} for (y, x) in peaks]
    ys = cluster([c['y'] for c in cells], h * 0.4)
    for c in cells:
        c['row'] = min(range(len(ys)), key=lambda i: abs(ys[i] - c['y']))
    for r in range(len(ys)):
        band = sorted([c for c in cells if c['row'] == r], key=lambda c: c['x'])
        for i, c in enumerate(band):
            c['col'] = i
    return cells, (float(w), float(h), float(w), float(h))


def lattice_fit(peaks, w, h):
    """How regular the detected peaks are: peak count times the share sitting on a lattice."""
    if len(peaks) < 6:
        return 0.0, 0.0, 0.0
    xs = np.array(sorted(p[1] for p in peaks), float)
    ys = np.array(sorted(p[0] for p in peaks), float)

    def pitch(v, minsep):
        d = np.diff(v)
        d = d[d > minsep]
        return float(np.median(d)) if len(d) else 0.0

    px = pitch(xs, w * 0.5)
    py = pitch(ys, h * 0.5)
    if px <= 0 or py <= 0:
        return 0.0, px, py

    def resid(v, p):
        r = np.abs((v - v.min()) % p)
        return np.minimum(r, p - r)

    fx = float((resid(xs, px) < 0.18 * px).mean())
    fy = float((resid(ys, py) < 0.18 * py).mean())
    return len(peaks) * fx * fy, px, py


def find_grid(img):
    """Locate card thumbnails from their frames, then complete the lattice by pitch."""
    rgb = np.asarray(img.convert('RGB')).astype(np.int16)
    m = frame_mask(rgb)
    boxes = []
    for (x, y, w, h) in components(m):
        if w < 18 or h < 22 or w > 200 or h > 240:
            continue
        if not (0.35 <= w / float(h) <= 1.15):
            continue
        boxes.append((x, y, w, h))
    if len(boxes) < 3:
        return None, None
    mw = float(np.median([b[2] for b in boxes]))
    mh = float(np.median([b[3] for b in boxes]))
    boxes = [b for b in boxes if 0.72 * mw <= b[2] <= 1.35 * mw and 0.68 * mh <= b[3] <= 1.40 * mh]
    if len(boxes) < 3:
        return None, None
    fw = float(np.median([b[2] for b in boxes]))
    fh = float(np.median([b[3] for b in boxes]))
    xs = cluster([b[0] for b in boxes], fw * 0.35)
    ys = cluster([b[1] for b in boxes], fh * 0.35)
    difx = [b - a for a, b in zip(xs, xs[1:]) if b - a > fw * 0.55]
    dify = [b - a for a, b in zip(ys, ys[1:]) if b - a > fh * 0.55]
    pitch_x = float(np.median(difx)) if difx else fw * 1.08
    pitch_y = float(np.median(dify)) if dify else fh * 1.32
    x0, y0 = min(xs), min(ys)
    W, H = img.size
    # complete the lattice one step beyond what was detected, so cards whose frame
    # did not survive the colour test still get a slot to be judged on
    nx = int((max(xs) - x0) / pitch_x) + 2
    ny = int((max(ys) - y0) / pitch_y) + 2
    cells = []
    for j in range(ny):
        for i in range(nx):
            x = int(round(x0 + i * pitch_x))
            y = int(round(y0 + j * pitch_y))
            if x < 0 or y < 0 or x + pitch_x > W + pitch_x * 0.5 or y + pitch_y > H + pitch_y * 0.5:
                continue
            cells.append({'x': x, 'y': y, 'row': j, 'col': i})
    return cells, (fw, fh, pitch_x, pitch_y)


def card_mask(rgb):
    """Bright, saturated card frames: tan (monsters), green (spells), magenta (traps),
    blue (ritual/fusion accents). Duller backgrounds stay out."""
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    sat = (mx - mn) / np.maximum(mx, 1)
    tan = (R > 120) & (R - B > 45) & (R - G > 18) & (G > 60)
    green = (G > 85) & (G - R > 25) & (G - B > 5)
    magenta = (R > 95) & (B > 85) & (R - G > 30) & (B - G > 20)
    blue = (B > 105) & (B - R > 30) & (B - G > 8)
    return (tan | green | magenta | blue) & (sat > 0.25) & (mx > 90)


def find_grid_v2(img):
    """Find the deck grid from the card frames themselves, then fill in the lattice
    between the outermost detected cards. Returns (cells, (w, h, pitch_x, pitch_y))."""
    rgb = np.asarray(img.convert('RGB')).astype(np.int16)
    m = card_mask(rgb)
    boxes = []
    for (x, y, w, h) in components(m):
        if 22 <= w <= 140 and 28 <= h <= 170 and 0.5 <= w / float(h) <= 1.05:
            boxes.append((x, y, w, h))
    if len(boxes) < 4:
        return None, None
    # card boxes are the largest coherent group of equal-sized frames; small
    # fragments from art and text are the noise that outnumbers them otherwise
    bins = {}
    for b in boxes:
        bins.setdefault((int(round(b[2] / 6.0)), int(round(b[3] / 6.0))), []).append(b)
    group = max(bins.values(), key=lambda g: (len(g), float(np.median([b[2] * b[3] for b in g]))))
    cw = float(np.median([b[2] for b in group]))
    ch = float(np.median([b[3] for b in group]))
    boxes = [b for b in boxes if 0.8 * cw <= b[2] <= 1.22 * cw and 0.8 * ch <= b[3] <= 1.22 * ch]
    if len(boxes) < 4:
        return None, None
    cw = float(np.median([b[2] for b in boxes]))
    ch = float(np.median([b[3] for b in boxes]))
    xs = cluster([b[0] for b in boxes], cw * 0.45)
    ys = cluster([b[1] for b in boxes], ch * 0.45)
    difx = [b - a for a, b in zip(xs, xs[1:]) if b - a > cw * 0.6]
    dify = [b - a for a, b in zip(ys, ys[1:]) if b - a > ch * 0.6]
    px = float(np.median(difx)) if difx else cw * 1.03
    py = float(np.median(dify)) if dify else ch * 1.36
    x0, y0 = float(min(xs)), float(min(ys))
    xmax, ymax = float(max(xs)), float(max(ys))
    W, H = img.size
    # walk the whole grid area on the measured pitch; a slot is kept only when its
    # frame ring is really there, which is what tells occupied slots from empty ones
    cells = []
    j = 0
    while y0 + j * py + ch <= H:
        i = 0
        while x0 + i * px + cw <= W:
            x, y = int(round(x0 + i * px)), int(round(y0 + j * py))
            if x >= 0 and y >= 0 and x + cw <= W and y + ch <= H:
                bw = max(2, int(cw * 0.12))
                bh = max(2, int(ch * 0.12))
                sub = m[y:y + int(ch), x:x + int(cw)]
                ring = np.zeros_like(sub)
                ring[:bh, :] = True
                ring[-bh:, :] = True
                ring[:, :bw] = True
                ring[:, -bw:] = True
                occ = float(sub[ring].mean())
                if occ >= 0.62:
                    cells.append({'x': x, 'y': y, 'row': j, 'col': i, 'occ': occ})
            i += 1
        j += 1
    if not cells:
        return None, None
    return cells, (cw, ch, px, py)


def find_row_grid(img, band_top):
    """Second, smaller grid below the main deck (the fusion row). Correlate a few real
    card faces over the band, then keep the horizontal line of peaks that sits on a
    regular pitch. Returns (cells, (w, h)) with absolute coordinates."""
    W, H = img.size
    band = img.crop((0, band_top, W, H))
    gray = np.asarray(band.convert('L'), np.float32)
    best = None
    for w in range(36, 66, 4):
        h = int(round(w * 1.25))
        resp = None
        for tpl in sample_templates(FOLDER_FOR_TEMPLATES, w, h, n=6):
            sc = ncc_map(gray, tpl)
            resp = sc if resp is None else np.maximum(resp, sc)
        if resp is None:
            continue
        mx = _max_filter(resp, max(1, int(h * 0.55) // 2), max(1, int(w * 0.55) // 2))
        peaks = np.argwhere((resp >= 0.52) & (resp >= mx - 1e-6))
        if len(peaks) < 5:
            continue
        ys = cluster([p[0] for p in peaks], h * 0.45)
        for y in ys:
            line = sorted([int(p[1]) for p in peaks if abs(p[0] - y) <= h * 0.45])
            if len(line) < 5:
                continue
            diffs = [b - a for a, b in zip(line, line[1:]) if b - a > w * 0.5]
            if len(diffs) < 4:
                continue
            pitch = float(np.median(diffs))
            share = float(np.mean([abs(d - pitch) <= pitch * 0.25 for d in diffs]))
            if share < 0.6:
                continue
            cells = []
            for i, x in enumerate(line):
                cells.append({'x': int(x - w // 2), 'y': int(y + band_top - h // 2), 'row': 0, 'col': i, 'occ': 1.0})
            score = len(cells) * share
            if best is None or score > best[0]:
                best = (score, cells, (w, h))
    if best is None:
        return None, None
    return best[1], best[2]


# ---------------------------------------------------------------- matching
def match_cell(img, cell, index, w, h, offsets=(-3, -2, -1, 0, 1, 2, 3), topk=5):
    best = None
    for dx in offsets:
        for dy in offsets:
            x, y = cell['x'] + dx, cell['y'] + dy
            if x < 0 or y < 0 or x + w > img.size[0] or y + h > img.size[1]:
                continue
            crop = img.crop((x, y, x + w, y + h))
            qd = art_desc(crop)
            qc = colour_desc(crop)
            qh = frame_hue(crop)
            dh = np.abs(((index.hue - qh + 180) % 360) - 180)
            gate = dh <= HUE_GATE
            if gate.sum() < 12:
                gate = np.ones(len(index.pwd), bool)
            cs = np.where(gate, index.col @ qc, -9)
            short = np.argsort(-cs)[:max(topk * 8, 60)]
            sc = GREY_W * (index.desc[short] @ qd) + (1.0 - GREY_W) * cs[short]
            i = int(np.argmax(sc))
            if best is None or sc[i] > best[0]:
                best = (float(sc[i]), int(short[i]), qc, qd, gate)
    if best is None:
        return {'status': 'empty', 'score': 0.0, 'margin': 0.0, 'cands': []}
    _, _, qc, qd, gate = best
    cs = np.where(gate, index.col @ qc, -9)
    short = np.argsort(-cs)[:max(topk * 8, 60)]
    sc = GREY_W * (index.desc[short] @ qd) + (1.0 - GREY_W) * cs[short]
    order = short[np.argsort(-sc)]
    scores = GREY_W * (index.desc[order] @ qd) + (1.0 - GREY_W) * cs[order]
    cands = [{'pwd': str(index.pwd[i]), 'score': float(s), 'lang': str(index.lang[i])}
             for i, s in zip(order[:topk], scores[:topk])]
    margin = cands[0]['score'] - cands[1]['score'] if len(cands) > 1 else 0.0
    if cands[0]['score'] < OCCUPIED:
        return {'status': 'empty', 'score': cands[0]['score'], 'margin': margin, 'cands': cands}
    ok = cands[0]['score'] >= MIN_SCORE and margin >= MIN_MARGIN
    return {'status': 'ok' if ok else 'uncertain', 'score': cands[0]['score'],
            'margin': margin, 'cands': cands}


def calibrate(img, cells, sources, fw, fh, sample=6):
    """Pick the cell size that makes a sample of slots match best."""
    step = max(1, len(cells) // sample)
    probe = cells[::step][:sample]
    best = None
    for wf in (1.02, 1.07, 1.12):
        w = max(24, int(round(fw * wf)))
        h = max(30, int(round(fh * 1.05)))
        idx = get_index(sources, w, h)
        tot = sum(match_cell(img, c, idx, w, h, offsets=(0,))['score'] for c in probe)
        if best is None or tot > best[0]:
            best = (tot, w, h, idx)
    _, w0, _, _ = best
    best = None
    for hf in (1.00, 1.06, 1.12):
        h = max(30, int(round(fh * hf)))
        idx = get_index(sources, w0, h)
        tot = sum(match_cell(img, c, idx, w0, h, offsets=(0,))['score'] for c in probe)
        if best is None or tot > best[0]:
            best = (tot, w0, h, idx)
    _, w, h, idx = best
    return w, h, idx


def assign_zones(cells):
    rows = sorted({c['row'] for c in cells})
    widths = {r: len([c for c in cells if c['row'] == r]) for r in rows}
    med_w = float(np.median(list(widths.values()))) if widths else 0.0
    if not rows:
        return
    y = {r: float(np.mean([c['y'] for c in cells if c['row'] == r])) for r in rows}
    gaps = [y[b] - y[a] for a, b in zip(rows, rows[1:])]
    base = float(np.median(gaps)) if gaps else 100.0
    zone, prev = 0, None
    for r in rows:
        if prev is not None and y[r] - y[prev] > base * 1.45:
            zone += 1
        for c in cells:
            if c['row'] == r:
                c['zone'] = zone
        prev = r
    # a short row under the deck is the fusion deck, not a main-deck row
    for r in [rows[-1]]:
        if len(rows) > 1 and widths[r] < max(3.0, med_w * 0.5):
            for c in cells:
                if c['row'] == r:
                    c['zone'] = 2


def align_grid(img, cells, idx, w, h, span=10, step=2):
    """Slide the whole lattice by a few pixels and keep the offset where the sample of
    slots matches best. Frame boxes sit a little off the drawn thumbnail."""
    probe = cells[::max(1, len(cells) // 8)][:8]
    best = (None, -1.0)
    for dx in range(-span, span + 1, step):
        for dy in range(-span, span + 1, step):
            tot = 0.0
            for c in probe:
                r = match_cell(img, {'x': c['x'] + dx, 'y': c['y'] + dy}, idx, w, h, offsets=(0,))
                tot += r['cands'][0]['score'] if r['cands'] else 0.0
            if tot > best[1]:
                best = ((dx, dy), tot)
    dx, dy = best[0]
    for c in cells:
        c['x'] += dx
        c['y'] += dy
    return cells, best[0]



def _probe_desc(img, x, y, w, h):
    crop = img.crop((x, y, x + w, y + h))
    return art_desc(crop), colour_desc(crop), frame_hue(crop)


def match_grid_fast(img, cells, index, w, h, coarse=(-2, 0, 2), topk=5):
    """Match every cell in one pass.

    The per-cell version tried 49 offsets around each slot, which is 49 crops and 49 matrix
    products per card and dominates the run time on a phone. Here a 3x3 coarse sweep over a
    quarter of the reference set picks an offset, one pixel of refinement follows, and then
    every cell is described once at its chosen offset and scored against the whole index in a
    single matrix product.
    """
    W, H = img.size
    sub = index.desc[::4]
    subc = index.col[::4]

    def score_at(x, y):
        if x < 0 or y < 0 or x + w > W or y + h > H:
            return None
        qd, qc, _ = _probe_desc(img, x, y, w, h)
        sc = GREY_W * (sub @ qd) + (1.0 - GREY_W) * (subc @ qc)
        return float(sc.max()), qd, qc

    chosen = []
    for c in cells:
        best = None
        for dx in coarse:
            for dy in coarse:
                r = score_at(c['x'] + dx, c['y'] + dy)
                if r and (best is None or r[0] > best[0]):
                    best = (r[0], dx, dy)
        if best is None:
            chosen.append((0, 0))
            continue
        cx, cy = best[1], best[2]
        for dx in (cx - 1, cx, cx + 1):
            for dy in (cy - 1, cy, cy + 1):
                r = score_at(c['x'] + dx, c['y'] + dy)
                if r and r[0] > best[0]:
                    best = (r[0], dx, dy)
        chosen.append((best[1], best[2]))

    QD = np.zeros((len(cells), index.desc.shape[1]), np.float32)
    QC = np.zeros((len(cells), index.col.shape[1]), np.float32)
    QH = np.zeros(len(cells), np.float32)
    for i, (c, (dx, dy)) in enumerate(zip(cells, chosen)):
        x = min(max(c['x'] + dx, 0), max(0, W - w))
        y = min(max(c['y'] + dy, 0), max(0, H - h))
        qd, qc, qh = _probe_desc(img, x, y, w, h)
        QD[i], QC[i], QH[i] = qd, qc, qh
        c['x'], c['y'] = x, y

    dh = np.abs(((index.hue[None, :] - QH[:, None] + 180) % 360) - 180)
    gate = dh <= HUE_GATE
    colours = np.where(gate, QC @ index.col.T, -9.0)
    total = GREY_W * (QD @ index.desc.T) + (1.0 - GREY_W) * colours

    out = []
    for i, c in enumerate(cells):
        row = total[i]
        order = np.argsort(-row)[:max(topk * 3, 15)]
        cands = [{'pwd': str(index.pwd[j]), 'score': float(row[j]), 'lang': str(index.lang[j])}
                 for j in order[:topk]]
        margin = cands[0]['score'] - cands[1]['score'] if len(cands) > 1 else 0.0
        if cands[0]['score'] < OCCUPIED:
            status = 'empty'
        elif cands[0]['score'] >= MIN_SCORE and margin >= MIN_MARGIN:
            status = 'ok'
        else:
            status = 'uncertain'
        out.append({'row': c['row'], 'col': c['col'], 'x': c['x'], 'y': c['y'],
                    'w': w, 'h': h, 'status': status, 'score': cands[0]['score'],
                    'margin': margin, 'cands': cands, 'zone': c.get('zone', 0)})
    return out

def _match_grid(img, cells, index, w, h, zone):
    idx = get_index(index.specs, w, h)
    cells, _ = align_grid(img, cells, idx, w, h)
    out = []
    for c in cells:
        r = match_cell(img, c, idx, w, h)
        r.update({k: c[k] for k in ('row', 'col')})
        r['x'], r['y'], r['w'], r['h'] = c['x'], c['y'], w, h
        r['zone'] = zone
        out.append(r)
    return out


# ---------------------------------------------------------------- lattice detection
# The frame-colour masks above were tuned on one game's screenshots and fall apart when the
# thumbnails are small and JPEG-compressed: the card borders are one or two pixels wide, so
# connected components break them into noise. What survives compression is the grid itself.
# Cards in a deck screen sit on a regular pitch and every row of them shares the same column
# edges, so take the pitch from the image's own edge profiles, then let the matcher choose
# the offset and the cell size by scoring a sample of slots.

SAMPLE = 6          # slots scored while fitting the grid
OK_SCORE = 0.52     # match score good enough to call the card confident
LOW_SCORE = 0.40    # below this the slot is treated as empty


def _edge_profiles(gray):
    gx = np.abs(np.diff(gray, axis=1))
    gx = np.pad(gx, ((0, 0), (1, 0)))
    gy = np.abs(np.diff(gray, axis=0))
    gy = np.pad(gy, ((1, 0), (0, 0)))
    return gx.sum(0), gy.sum(1)


def _smooth(p, k=3):
    if k <= 1:
        return p
    ker = np.ones(k, np.float32) / k
    return np.convolve(p, ker, mode='same')


def _period_candidates(prof, lo, hi, topn=3, minpts=6):
    """Periods whose lattice points land on profile peaks, best first.

    Scored as a z-score, so a period with many aligned peaks beats a long period that
    happens to hit a couple of bright spots."""
    prof = np.asarray(prof, np.float32)
    n = len(prof)
    mu, sd = float(prof.mean()), float(prof.std()) + 1e-6
    best = {}
    for p in range(max(6, lo), hi + 1):
        if n // p < minpts:
            break
        for f in range(p):
            idx = np.arange(f, n, p)
            z = (float(prof[idx].mean()) - mu) / (sd / np.sqrt(len(idx)))
            if p not in best or z > best[p][0]:
                best[p] = (z, f)
    return sorted(((z, p, f) for p, (z, f) in best.items()), reverse=True)[:topn]


def _boxblur(x, r):
    k = 2 * r + 1
    p = np.pad(x, ((r + 1, r), (r + 1, r)), mode='edge')
    c = p.cumsum(0).cumsum(1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _autocorr_peaks(gray, lo=18, hi=220, topn=10):
    """Strongest repeats of the whole picture: a deck grid repeats itself once per card.

    Two dimensions at once is what makes this reliable - the row of thumbnails repeats at a
    lag that has to be right in both directions at the same time, which the stone wall and
    the panel borders behind it are not."""
    h, w = gray.shape
    hp = gray - _boxblur(gray, 6)
    hp = hp - hp.mean()
    F = np.fft.rfft2(hp, s=(2 * h, 2 * w))
    a = np.fft.irfft2(F * np.conj(F), s=(2 * h, 2 * w))
    a = a / (abs(a[0, 0]) + 1e-9)
    hy = min(hi, h - 1)
    hx = min(hi, w - 1)
    sub = a[lo:hy, lo:hx]
    peaks = []
    for y in range(1, sub.shape[0] - 1):
        for x in range(1, sub.shape[1] - 1):
            v = float(sub[y, x])
            if v <= 0.02:
                continue
            if v >= float(sub[y - 1:y + 2, x - 1:x + 2].max()) - 1e-9:
                peaks.append((v, y + lo, x + lo))
    peaks.sort(reverse=True)
    return peaks[:topn]


def _col_pitch_candidates(gray, py, topn=6):
    """Column pitches to try: every repeat of the picture divided down, plus what the column
    edge profile prefers. A card is wider than tall times about 1.2 to 1.9, and a row pitch
    holds a card plus the gap under it, which bounds the search."""
    lo = max(12, int(round(py * 0.20)))
    hi = max(lo + 2, int(round(py * 0.72)))
    out = []
    for v, dy, dx in _autocorr_peaks(gray):
        for k in (1, 2, 3, 4, 5):
            c = int(round(dx / float(k)))
            if lo <= c <= hi and c not in out:
                out.append(c)
    V, _ = _edge_profiles(gray)
    for _, p, _ in _period_candidates(_smooth(V), lo, hi, topn=3, minpts=5):
        if p not in out:
            out.append(p)
    return out[:topn]


def _lattice(px, py, x0, y0, w, h, W, H):
    cells = []
    y, j = float(y0), 0
    while y + h <= H + 0.5:
        x, i = float(x0), 0
        while x + w <= W + 0.5:
            if x >= -0.5 and y >= -0.5:
                cells.append({'x': int(round(x)), 'y': int(round(y)), 'row': j, 'col': i})
            x += px
            i += 1
        y += py
        j += 1
    return cells


def describe_cells(img, cells, w, h):
    """Descriptors for a set of slots in one pass. Every crop is described at its own size:
    art_desc and colour_desc normalise the artwork window, so a small thumbnail and a big
    one give comparable vectors and the reference index only has to be built once."""
    n = len(cells)
    QD = np.zeros((n, AW * AH), np.float32)
    QC = np.zeros((n, 6 * 6 * 3), np.float32)
    QH = np.zeros(n, np.float32)
    W, H = img.size
    for i, c in enumerate(cells):
        x = min(max(c['x'], 0), max(0, W - w))
        y = min(max(c['y'], 0), max(0, H - h))
        crop = img.crop((x, y, x + w, y + h))
        QD[i] = art_desc(crop)
        QC[i] = colour_desc(crop)
        QH[i] = frame_hue(crop)
        c['x'], c['y'] = x, y
    return QD, QC, QH


def top_matches(index, QD, QC, QH, topk=5):
    dh = np.abs(((index.hue[None, :] - QH[:, None] + 180) % 360) - 180)
    gate = dh <= HUE_GATE
    colours = np.where(gate, QC @ index.col.T, -9.0)
    total = GREY_W * (QD @ index.desc.T) + (1.0 - GREY_W) * colours
    out = []
    for i in range(total.shape[0]):
        row = total[i]
        order = np.argsort(-row)[:max(topk * 6, 40)]
        # the same card can be in the index twice (Arabic face and English face), so
        # candidates are one per password: the margin must be against a different card,
        # not against the same card's other face
        cands, seen = [], set()
        for j in order:
            pw = str(index.pwd[j])
            if pw in seen:
                continue
            seen.add(pw)
            cands.append({'pwd': pw, 'score': float(row[j]), 'lang': str(index.lang[j]),
                          'file': os.path.basename(index.paths[j])})
            if len(cands) >= topk:
                break
        margin = cands[0]['score'] - cands[1]['score'] if len(cands) > 1 else 0.0
        out.append({'score': cands[0]['score'], 'margin': margin, 'cands': cands})
    return out


def _sample(cells, n=SAMPLE):
    if len(cells) <= n:
        return list(cells)
    step = max(1, len(cells) // n)
    return list(cells[::step][:n])


def _geom_score(img, index, cells, w, h, n=SAMPLE):
    """How much a candidate grid looks like a deck screen: the share of sampled slots that
    match a real card well. A mean is too forgiving here, because a wrong grid still finds
    something to match; the fraction of good slots separates the real grid clearly."""
    probe = _sample(cells, n)
    if not probe:
        return -1.0
    QD, QC, QH = describe_cells(img, probe, w, h)
    sc = [r['score'] for r in top_matches(index, QD, QC, QH, topk=2)]
    good = float(np.mean([s >= 0.47 for s in sc]))
    strong = float(np.mean([s >= 0.58 for s in sc]))
    return strong + 0.5 * good + 0.05 * min(1.0, len(cells) / 20.0)


def _runs(mask):
    """Start and end of every run of True, as a list of (start, end) inclusive."""
    out = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _border_lattice(starts, lo, hi):
    """The deck's own columns: the longest run of equally spaced bright borders.

    Scored by the longest *consecutive* stretch, so a pitch that only clips a border here and
    there in the side panels cannot beat the rhythm of the real grid."""
    if len(starts) < 3:
        return 0, []
    best = (0, 0, [])
    for pitch in range(lo, hi + 1):
        for s in starts:
            idx = sorted(set(int(round((x - s) / float(pitch))) for x in starts
                             if min((x - s) % pitch, pitch - (x - s) % pitch) <= 2))
            longest = run = 1
            for a, b in zip(idx, idx[1:]):
                run = run + 1 if b == a + 1 else 1
                longest = max(longest, run)
            if longest > best[0] or (longest == best[0] and pitch > best[1]):
                line = [s + k * pitch for k in idx]
                best = (longest, pitch, line)
    if best[0] < 3:
        return 0, []
    return best[1], sorted(best[2])


def _row_bands(mask, xs, py, H):
    """Where the cards are, vertically.

    Card frames are saturated tan, green, magenta or blue; the panel behind them is grey. So
    down the columns where the card borders sit, a row belongs to a card when most of those
    columns are frame-coloured. That gives the card's own height instead of a guess from the
    pitch, which is what the grid needed: the gap between rows is a third of the pitch here
    and a fifth there."""
    if not xs:
        return []
    frac = mask[:, xs].mean(1)
    gap = max(3, int(0.15 * py))
    runs = [(a, b) for a, b in _runs(frac > 0.45) if b - a + 1 >= max(4, int(0.05 * py))]
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] - 1 <= gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    lo, hi = max(12, int(0.40 * py)), int(1.20 * py)
    return [(a, b) for a, b in merged if lo <= b - a + 1 <= hi]


def _extend_rows(mask, xs, bands, py, H):
    """Add the rows that only hold a few cards.

    A side deck or a partly filled row has cards in some columns and empty panel in the rest,
    so it never looks like a full row of frames. Rows sit on the pitch though, so any empty
    slot on that pitch that still shows frames in a quarter of the columns is a row."""
    if not bands:
        return bands
    h = sorted(b - a + 1 for a, b in bands)[len(bands) // 2]
    h = min(h, int(1.05 * py))
    y0 = bands[0][0]
    have = [a for a, b in bands]
    out = list(bands)
    k = 0
    while y0 + k * py + h <= H:
        yy = y0 + k * py
        if not any(abs(yy - a) < 0.3 * py for a in have):
            # the slot only counts if the card borders really sit on these columns: a side
            # deck drawn at its own narrower pitch looks like a row here but is not one
            cf = mask[yy:yy + h].mean(0)
            if np.mean([cf[x] >= 0.8 for x in xs]) >= 0.35:
                out.append((yy, yy + h - 1))
        k += 1
    return sorted(out)


def _card_width(mask, line, px, bands, H):
    """How wide a card actually is, from the thin unpainted gap that ends it.

    Cards on these screens either touch or leave a few grey pixels between them, and that gap
    is the only place where the frame colour stops before the next border starts. Reading it
    off the row band beats assuming the card fills the whole column pitch."""
    cf = mask[bands[0][0]:bands[0][1] + 1].mean(0)
    widths = []
    for i, x in enumerate(line):
        nxt = line[i + 1] if i + 1 < len(line) else min(len(cf), x + px)
        if nxt <= x + 6:
            continue
        end = nxt
        j = nxt - 1
        while j > x + 4 and cf[j] < 0.45:
            end = j
            j -= 1
        widths.append(end - x)
    if not widths:
        return max(8, px - 2)
    widths.sort()
    w = int(widths[len(widths) // 2])
    return max(8, min(px, w))


def find_grid_v3(img):
    """Find the deck grid from the card borders themselves.

    Every card in these deck screens has a light, saturated border, so a column running
    through a border is bright for the whole height of a card while a column through the gaps
    is not. That single measurement - the darkest pixel down a column inside one row band -
    gives the card columns straight out, and it survives the JPEG mush that breaks a colour
    mask into confetti. The row pitch comes from the picture's own repeats, and the card's
    height from where the borders actually start and stop."""
    W, H = img.size
    if W < 80 or H < 80:
        return None, None
    gray = np.asarray(img.convert('L'), np.float32)
    gy = np.pad(np.abs(np.diff(gray, axis=0)), ((1, 0), (0, 0)))
    ys = _period_candidates(_smooth(gy.sum(1)), 18, max(19, min(220, H // 2)), topn=1, minpts=4)
    if not ys:
        return None, None
    py = ys[0][1]
    band = int(round(py * 0.72))
    if band >= H:
        return None, None

    best = (-1.0, 0)
    for phi in range(py):
        if phi + band > H:
            continue
        cm = gray[phi:phi + band].min(0)
        sc = float(np.percentile(cm, 92) - np.median(cm))
        if sc > best[0]:
            best = (sc, phi)
    phi = best[1]
    cm = gray[phi:phi + band].min(0)
    thr = np.median(cm) + 0.55 * (np.percentile(cm, 92) - np.median(cm))
    starts = [a for a, b in _runs(cm > thr)]
    px, line = _border_lattice(starts, 14, max(15, W // 3))
    if not line:
        return None, None
    line = [x for x in line if 0 <= x < W]
    if len(line) < 3:
        return None, None

    mask = frame_mask(np.asarray(img.convert('RGB'), np.float32))
    xs = [min(W - 1, x + 1) for x in line]
    bands = _row_bands(mask, xs, py, H)
    w = _card_width(mask, line, px, bands, H) if bands else max(8, px - 2)
    if bands:
        bands = _extend_rows(mask, xs, bands, py, H)

    cells = []
    if bands:
        # one row of cards per band, snapped to where the borders really start
        for j, (a, b) in enumerate(bands):
            hh = b - a + 1
            if hh > int(py * 1.15):
                hh = int(round(py * 0.72))
            for i, x in enumerate(line):
                if x + w <= W:
                    cells.append({'x': int(x), 'y': int(a), 'row': j, 'col': i, 'h': hh})
    else:
        xs = [min(W - 1, x + 2) for x in line]
        rm = np.array([gray[y, xs].min() for y in range(H)])
        lo, hi = max(0, phi - 16), min(H, phi + 16)
        y0 = lo + int(np.argmax(rm[lo:hi]))
        y, j = y0, 0
        while y + band <= H:
            for i, x in enumerate(line):
                if x + w <= W:
                    cells.append({'x': int(x), 'y': int(y), 'row': j, 'col': i, 'h': band})
            y += py
            j += 1
    if not cells:
        return None, None
    hs = sorted(min(c['h'], int(1.05 * py)) for c in cells)
    h = int(hs[len(hs) // 2])
    for c in cells:
        c['h'] = h
    return cells, (w, h)


def _geom_objective(img, probe, index, w, h, dx, dy):
    moved = [{'x': c['x'] + dx, 'y': c['y'] + dy} for c in probe]
    QD, QC, QH = describe_cells(img, moved, w, h)
    res = top_matches(index, QD, QC, QH, topk=2)
    n_ok = sum(1 for r in res if classify(r['score'], r['margin']) == 'ok')
    mean_margin = float(np.mean([min(r['margin'], 0.15) for r in res]))
    return n_ok + mean_margin


def _full_objective(img, probe, index, w, h, dx, dy):
    """Same measure as _geom_objective but through the real matcher, with its per-slot
    offset search, so a size is judged the way it will actually be used."""
    moved = [{'x': c['x'] + dx, 'y': c['y'] + dy} for c in probe]
    res = match_cells(img, moved, index, w, h)
    n_ok = sum(1 for r in res if classify(r['score'], r['margin']) == 'ok')
    mean_margin = float(np.mean([min(r['margin'], 0.15) for r in res]))
    return n_ok + mean_margin


def refine_geometry(img, cells, index, w, h, n_probe=16, keep=5):
    """Fit the card box to this picture by how well real cards match it.

    The detector measures the pitch well but the card's own width and height only roughly,
    and a box a few pixels off is what leaves half the cards uncertain on small screenshots.
    Stage one ranks a spread of sizes and small grid shifts with a cheap measure. Stage two
    re-scores the best few, and the detector's own box, through the real matcher. The
    detector's box is kept unless another clearly beats it."""
    if not cells:
        return cells, w, h
    step = max(1, len(cells) // n_probe)
    probe = cells[::step][:n_probe]
    cand = {(w, h, 0, 0): _geom_objective(img, probe, index, w, h, 0, 0)}
    for dw in range(-5, 3):
        for dh in range(-14, 7, 2):
            ww, hh = w + dw, h + dh
            if ww >= 10 and hh >= 14 and (dw or dh):
                cand[(ww, hh, 0, 0)] = _geom_objective(img, probe, index, ww, hh, 0, 0)
    top = sorted(cand, key=lambda k: -cand[k])[:keep]
    shifted = {}
    for ww, hh, _, _ in top[:2]:
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
            shifted[(ww, hh, dx, dy)] = _geom_objective(img, probe, index, ww, hh, dx, dy)
    pool = list(top) + sorted(shifted, key=lambda k: -shifted[k])[:3]
    if (w, h, 0, 0) not in pool:
        pool.append((w, h, 0, 0))
    scored = {k: _full_objective(img, probe, index, *k) for k in pool}
    best = max(scored, key=lambda k: scored[k])
    if scored[best] < scored[(w, h, 0, 0)] + 1.5:
        return cells, w, h
    ww, hh, dx, dy = best
    for c in cells:
        c['x'] += dx
        c['y'] += dy
    return cells, ww, hh


def align_rows(img, cells, index, w, h):
    """Slide each row sideways to its best fit.

    Deck screens centre a row of cards, so a row holding fewer cards starts at a different x
    from the row above it. One offset per row, chosen by the matcher, is enough."""
    rows = {}
    for c in cells:
        rows.setdefault(c['row'], []).append(c)
    for r, group in rows.items():
        xs = sorted(c['x'] for c in group)
        px = int(np.median(np.diff(xs))) if len(xs) > 1 else w + 3
        probe = group[::max(1, len(group) // 4)][:4]
        best = (-1.0, 0)
        for d in range(-px // 2, px // 2 + 1, max(1, px // 12)):
            moved = [{'x': c['x'] + d, 'y': c['y'], 'h': c['h']} for c in probe]
            QD, QC, QH = describe_cells(img, moved, w, h)
            sc = sum(r['score'] for r in top_matches(index, QD, QC, QH, topk=1)) / float(len(probe))
            if sc > best[0]:
                best = (sc, d)
        d = best[1]
        for c in group:
            c['x'] = max(0, min(img.size[0] - w, c['x'] + d))
    return cells


def match_cells(img, cells, index, w, h, span=2, topk=5):
    """Score every slot in one pass, with a small per-slot offset search.

    The crop has to sit on the card: a pixel or two either way moves the artwork window and
    drops the score, so each slot is described at five offsets and keeps the best. The old
    version tried forty-nine offsets per card and re-scored the index every time, which is
    what made a phone take over a minute.
    """
    W, H = img.size
    offsets = [(0, 0), (-span, 0), (span, 0), (0, -span), (0, span),
               (-span, -span), (span, span), (-span, span), (span, -span)]
    sub = index.desc[::3]
    subc = index.col[::3]

    def describe(x, y):
        crop = img.crop((x, y, x + w, y + h))
        return art_desc(crop), colour_desc(crop), frame_hue(crop)

    chosen = []
    for c in cells:
        best = None
        for dx, dy in offsets:
            x, y = c['x'] + dx, c['y'] + dy
            if x < 0 or y < 0 or x + w > W or y + h > H:
                continue
            qd, qc, _ = describe(x, y)
            sc = float((GREY_W * (sub @ qd) + (1.0 - GREY_W) * (subc @ qc)).max())
            if best is None or sc > best[0]:
                best = (sc, dx, dy)
        if best is None:
            chosen.append((0, 0))
        else:
            chosen.append((best[1], best[2]))

    QD = np.zeros((len(cells), AW * AH), np.float32)
    QC = np.zeros((len(cells), 6 * 6 * 3), np.float32)
    QH = np.zeros(len(cells), np.float32)
    for i, (c, (dx, dy)) in enumerate(zip(cells, chosen)):
        x = min(max(c['x'] + dx, 0), max(0, W - w))
        y = min(max(c['y'] + dy, 0), max(0, H - h))
        QD[i], QC[i], QH[i] = describe(x, y)
        c['x'], c['y'] = x, y
    return top_matches(index, QD, QC, QH, topk=topk)


RESCUE_SCORE = 0.58
RESCUE_MARGIN = 0.05
RESCUE_SIZES = ((0, 0), (-2, -5), (-2, 0), (0, -5), (-3, -8), (2, 4))


def rescue_uncertain(img, out, index, w, h):
    """Second look at the slots the first pass could not settle.

    A card box a couple of pixels off in size or position is the usual reason a slot scores
    in the middle. Each uncertain slot is re-described over a small set of boxes and takes a
    new answer only if one of them gives a clear win, held to a stricter bar than the first
    pass so that trying many boxes cannot talk a wrong card into being confident."""
    todo = [r for r in out if r['status'] == 'uncertain']
    if not todo:
        return out
    W, H = img.size
    best = [None] * len(todo)
    for dw, dh in RESCUE_SIZES:
        ww, hh = w + dw, h + dh
        if ww < 10 or hh < 14:
            continue
        for dx in (-2, 0, 2):
            for dy in (-2, 0, 2):
                slots = [{'x': r['x'] + dx + (w - ww) // 2 * 0, 'y': r['y'] + dy} for r in todo]
                QD, QC, QH = describe_cells(img, slots, ww, hh)
                for i, m in enumerate(top_matches(index, QD, QC, QH, topk=5)):
                    if m['score'] >= RESCUE_SCORE and m['margin'] >= RESCUE_MARGIN:
                        if best[i] is None or m['margin'] > best[i][0]['margin']:
                            best[i] = (m, slots[i]['x'], slots[i]['y'], ww, hh)
    for r, b in zip(todo, best):
        if b is None:
            continue
        m, x, y, ww, hh = b
        r.update({'status': 'ok', 'score': m['score'], 'margin': m['margin'], 'cands': m['cands'],
                  'x': x, 'y': y, 'w': ww, 'h': hh})
    return out


def classify(score, margin):
    if score >= OK_SCORE and margin >= MIN_MARGIN:
        return 'ok'
    if score >= LOW_SCORE:
        return 'uncertain'
    return 'empty'


def recognise(img, index, grid=None):
    W, H = img.size
    if grid is not None:
        cells, geom = grid
    else:
        cells, geom = find_grid_v3(img)
    if cells:
        w, h = int(geom[0]), int(geom[1])
        cells = align_rows(img, cells, index, w, h)
        out = []
        for c, r in zip(cells, match_cells(img, cells, index, w, h)):
            out.append({'row': c['row'], 'col': c['col'], 'x': c['x'], 'y': c['y'], 'w': w, 'h': h,
                        'status': classify(r['score'], r['margin']), 'score': r['score'],
                        'margin': r['margin'], 'cands': r['cands'], 'zone': 0})
        out = rescue_uncertain(img, out, index, w, h)
        keep = [r for r in out if r['status'] != 'empty']
        assign_zones(keep)
        for r in out:
            r.setdefault('zone', 0)
        return out, (w, h)

    cells, geom = find_grid_v2(img)
    if cells:
        w, h = int(round(geom[0])), int(round(geom[1]))
        out = []
        for c, r in zip(cells, match_cells(img, cells, index, w, h)):
            out.append({'row': c['row'], 'col': c['col'], 'x': c['x'], 'y': c['y'], 'w': w, 'h': h,
                        'status': classify(r['score'], r['margin']), 'score': r['score'],
                        'margin': r['margin'], 'cands': r['cands'], 'zone': 0})
        keep = [r for r in out if r['status'] != 'empty']
        assign_zones(keep)
        for r in out:
            r.setdefault('zone', 0)
        return out, (w, h)

    cells, geom = find_cells(img, index.folder)
    calibrated = False
    if not cells:
        cells, geom = find_grid(img)
        calibrated = True
    if not cells:
        return [], (0, 0)
    fw, fh, pitch_x, pitch_y = geom
    if calibrated:
        w, h, idx = calibrate(img, cells, index.specs, fw, fh)
    else:
        w, h = int(round(fw)), int(round(fh))
        idx = get_index(index.specs, w, h)
    out = []
    for c, r in zip(cells, match_cells(img, cells, idx, w, h)):
        out.append({'row': c['row'], 'col': c['col'], 'x': c['x'], 'y': c['y'], 'w': w, 'h': h,
                    'status': classify(r['score'], r['margin']), 'score': r['score'],
                    'margin': r['margin'], 'cands': r['cands'], 'zone': 0})
    keep = [r for r in out if r['status'] != 'empty']
    assign_zones(keep)
    for r in out:
        r.setdefault('zone', 0)
    return out, (w, h)


# ---------------------------------------------------------------- output
def write_ydk(results, path):
    zones = {z: [] for z in ZONES}
    for r in results:
        if r['status'] != 'ok':
            continue
        zones[ZONES[min(r.get('zone', 0), 2)]].append(r['cands'][0]['pwd'] if r['cands'] else '')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('#created by ydk_from_screenshot\n')
        f.write('#main\n')
        f.writelines(p + '\n' for p in zones['main'])
        f.write('#extra\n')
        f.writelines(p + '\n' for p in zones['fusion'])
        f.write('!side\n')
        f.writelines(p + '\n' for p in zones['side'])


def write_report(results, path, img_path):
    lines = ['screenshot: %s' % img_path, '']
    unsure = []
    for r in sorted(results, key=lambda r: (r['row'], r['col'])):
        if r['status'] == 'empty':
            continue
        cands = ', '.join('%s %.2f' % (c['pwd'], c['score']) for c in r['cands'][:3])
        lines.append('row %d col %2d  %-6s  %-9s  best %s %s  margin %.3f   [%s]' % (
            r['row'], r['col'], ZONES[min(r.get('zone', 0), 2)], r['status'],
            r['cands'][0]['pwd'] if r['cands'] else '-',
            '(' + r['cands'][0].get('lang', '?') + ')' if r['cands'] else '', r['margin'], cands))
        if r['status'] != 'ok':
            unsure.append(r)
    cards = [r for r in results if r['status'] != 'empty']
    lines += ['', 'cards: %d   confident: %d   uncertain: %d' % (
        len(cards), len(cards) - len(unsure), len(unsure))]
    if unsure:
        lines += ['', 'FIX THESE BY HAND (row/col counted from the top-left of the deck area):']
        for r in unsure:
            lines.append('  row %d col %2d  best guess %s   (%s)' % (
                r['row'], r['col'], r['cands'][0]['pwd'] if r['cands'] else '?',
                ', '.join('%s %.2f' % (c['pwd'], c['score']) for c in r['cands'][:3])))
    open(path, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


def draw_debug(img, results, path):
    out = img.copy()
    d = ImageDraw.Draw(out)
    for r in results:
        if r['status'] == 'empty':
            continue
        col = (0, 255, 0) if r['status'] == 'ok' else (255, 190, 0)
        d.rectangle([r['x'], r['y'], r['x'] + r['w'], r['y'] + r['h']], outline=col, width=2)
        d.text((r['x'] + 2, r['y'] + 2), (r['cands'][0]['pwd'] if r['cands'] else '?')[-4:], fill=col)
    out.save(path)


# ---------------------------------------------------------------- self test
def selftest(index, n_cards=30, seed=0):
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(index.pwd), size=n_cards, replace=False)
    cw, ch = index.cell
    cols = 10
    rows = (n_cards + cols - 1) // cols
    W = cols * (cw + 6) + 40
    H = rows * (ch + 14) + 40
    canvas = Image.new('RGB', (W, H), (78, 84, 96))
    truth = []
    for i, k in enumerate(picks):
        r, c = divmod(i, cols)
        x, y = 20 + c * (cw + 6), 20 + r * (ch + 14)
        canvas.paste(Image.open(index.paths[k]).convert('RGB').resize((cw, ch), Image.LANCZOS), (x, y))
        truth.append((x, y, str(index.pwd[k])))
    canvas = canvas.filter(ImageFilter.GaussianBlur(0.6))
    tmp = '/tmp/_selftest.png'
    canvas.save(tmp, quality=55)
    img = Image.open(tmp).convert('RGB')
    # test the matcher, not the detector: the slots are known here
    cells = [{'x': tx, 'y': ty, 'row': i // cols, 'col': i % cols}
             for i, (tx, ty, t) in enumerate(truth)]
    res = []
    for c, r in zip(cells, match_cells(img, cells, index, cw, ch)):
        res.append({'x': c['x'], 'y': c['y'], 'status': classify(r['score'], r['margin']),
                    'score': r['score'], 'margin': r['margin'], 'cands': r['cands']})
    cell = (cw, ch)
    hit = wrong = miss = extra = 0
    for r in res:
        if r['status'] == 'empty':
            continue
        near = [(abs(r['x'] - tx), t) for (tx, ty, t) in truth if abs(r['x'] - tx) <= 6 and abs(r['y'] - ty) <= 6]
        t = near[0][1] if near else None
        if t is None:
            extra += 1
            continue
        if r['status'] != 'ok':
            miss += 1
        elif r['cands'][0]['pwd'] == t:
            hit += 1
        else:
            wrong += 1
    total = hit + wrong + miss
    print('selftest: cell %dx%d  cards %d  correct %d  wrong %d  abstained %d  spurious %d  accuracy %.1f%%' % (
        cell[0], cell[1], total, hit, wrong, miss, extra, 100.0 * hit / max(total, 1)))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', required=True, action='append',
                    help='card image folder, repeatable; prefix with a language tag and a colon '
                         '(en:/path or ar:/path) when the folder name does not say it')
    ap.add_argument('--image')
    ap.add_argument('--out', default='deck.ydk')
    ap.add_argument('--cell', default='80x100', help='starting cell size for the index')
    ap.add_argument('--selftest', type=int, default=0)
    a = ap.parse_args()

    cw, ch = [int(v) for v in a.cell.lower().split('x')]
    index = Index(a.index, cw, ch)
    counts = {}
    for lg in index.lang:
        counts[lg] = counts.get(lg, 0) + 1
    print('index: %d cards (%s)' % (len(index.pwd), ', '.join('%s %d' % (k, v) for k, v in sorted(counts.items()))))

    if a.selftest:
        selftest(index, a.selftest)
        return
    if not a.image:
        raise SystemExit('need --image')

    img = Image.open(a.image).convert('RGB')
    results, cell = recognise(img, index)
    if not results:
        raise SystemExit('no cards found in %s' % a.image)
    cards = [r for r in results if r['status'] != 'empty']
    print('cell %dx%d  cards %d  confident %d  uncertain %d' % (
        cell[0], cell[1], len(cards), len([r for r in cards if r['status'] == 'ok']),
        len([r for r in cards if r['status'] == 'uncertain'])))
    write_ydk(results, a.out)
    write_report(results, a.out + '.report.txt', a.image)
    draw_debug(img, results, a.out + '.debug.png')
    print('wrote %s, %s.report.txt, %s.debug.png' % (a.out, a.out, a.out))


if __name__ == '__main__':
    main()
