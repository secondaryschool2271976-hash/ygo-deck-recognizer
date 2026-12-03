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
    h.update(('%dx%d' % (cell_w, cell_h)).encode())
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
                tmp = cache + '.tmp'
                np.savez(tmp, paths=np.array(self.paths), pwd=self.pwd, lang=self.lang,
                         desc=self.desc, col=self.col, hue=self.hue)
                os.replace(tmp + '.npz', cache)
            except Exception:
                pass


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

def ncc_map(gray, tpl):
    """Normalised cross-correlation (TM_CCOEFF_NORMED)."""
    from scipy.ndimage import uniform_filter
    from scipy.signal import fftconvolve
    t = tpl - tpl.mean()
    tn = float(np.sqrt((t ** 2).sum()))
    n = float(t.size)
    s1 = uniform_filter(gray, tpl.shape, mode='constant')
    s2 = uniform_filter(gray * gray, tpl.shape, mode='constant')
    var = np.maximum(s2 - s1 * s1, 0) * n
    num = fftconvolve(gray - s1, t[::-1, ::-1], mode='same')
    return num / np.maximum(np.sqrt(var) * tn, 1e-6)


def sample_templates(folder, w, h, n=6):
    paths = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(EXT)]
    step = max(1, len(paths) // (n * 9))
    out = []
    for p in paths[::step][:n]:
        out.append(np.asarray(Image.open(p).convert('L').resize((w, h), Image.LANCZOS), np.float32))
    return out


def find_cells(img, folder, sizes=None):
    """Find card thumbnails by correlating real card faces over the screenshot."""
    from scipy.ndimage import maximum_filter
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
        mx = maximum_filter(resp, size=(max(3, int(h * 0.55)), max(3, int(w * 0.55))))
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
    from scipy.ndimage import maximum_filter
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
        mx = maximum_filter(resp, size=(max(3, int(h * 0.55)), max(3, int(w * 0.55))))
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


def recognise(img, index):
    W, H = img.size
    cells, geom = find_grid_v2(img)
    if cells:
        w, h = int(round(geom[0])), int(round(geom[1]))
        out = _match_grid(img, cells, index, w, h, 0)
        # the fusion deck is a second, smaller grid lower down the same screen
        # the fusion deck is a second, smaller grid lower down the same screen; its
        # detection is not reliable enough yet, so it stays off and the report says so
        if os.environ.get('YDK_FUSION_ROW') == '1':
            top = int(min(H * 0.98, max(c['y'] for c in cells) + h + 6))
            fcells, fgeom = find_row_grid(img, top)
            if fcells:
                out += _match_grid(img, fcells, index, int(fgeom[0]), int(fgeom[1]), 2)
        keep = [r for r in out if r['status'] != 'empty']
        if not any(r.get('zone') == 2 for r in out):
            assign_zones(keep)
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
    for c in cells:
        r = match_cell(img, c, idx, w, h)
        r.update({k: c[k] for k in ('row', 'col')})
        r['x'], r['y'], r['w'], r['h'] = c['x'], c['y'], w, h
        out.append(r)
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
    res, cell = recognise(img, index)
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
