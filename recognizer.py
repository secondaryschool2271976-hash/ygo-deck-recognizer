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
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------- constants
AX0, AX1 = 0.055, 0.945    # artwork window, fractions of the card face
AY0, AY1 = 0.135, 0.675
AW, AH = 40, 48            # descriptor size
MIN_SCORE = 0.34           # floor for a confident match
MIN_MARGIN = 0.035         # top1 - top2 gap required to call it confident
OCCUPIED = 0.42            # below this the slot is treated as empty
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
    """Zero-mean, unit-norm high-pass descriptor of the artwork window."""
    w, h = im.size
    box = (int(w * AX0), int(h * AY0), int(w * AX1), int(h * AY1))
    g = im.convert('L').crop(box).resize((AW, AH), Image.LANCZOS)
    blur = g.filter(ImageFilter.GaussianBlur(radius=1.8))
    a = np.asarray(g, np.float32) - np.asarray(blur, np.float32)
    v = a.reshape(-1)
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


def colour_desc(im):
    """Coarse colour layout of the artwork window, used to shortlist candidates."""
    w, h = im.size
    box = (int(w * AX0), int(h * AY0), int(w * AX1), int(h * AY1))
    a = np.asarray(im.convert('RGB').crop(box).resize((6, 7), Image.BILINEAR), np.float32) / 255.0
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
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        boxes = []
        for i, sl in enumerate(ndimage.find_objects(lab)):
            if sl is None:
                continue
            boxes.append((sl[1].start, sl[0].start, sl[1].stop - sl[1].start, sl[0].stop - sl[0].start))
        return boxes
    except ImportError:
        pass
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    boxes = []
    cur = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        lab[y0, x0] = cur
        miny = maxy = y0
        minx = maxx = x0
        while stack:
            y, x = stack.pop()
            miny, maxy = min(miny, y), max(maxy, y)
            minx, maxx = min(minx, x), max(maxx, x)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = cur
                        stack.append((ny, nx))
        boxes.append((minx, miny, maxx - minx + 1, maxy - miny + 1))
    return boxes


# ---------------------------------------------------------------- index
def face_language(path):
    """Which face set an image belongs to: the Arabic renders are named ad_<password>,
    the English (classic) faces use their set-code name such as lob001."""
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    return 'ar' if stem.startswith('ad_') else 'en'


class Index:
    """Union of every face set given: each reference keeps its password and its language,
    so a screenshot may mix Arabic-faced and English-faced cards and each cell is matched
    against all references at once."""

    def __init__(self, sources, cell_w, cell_h):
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


_INDEX_CACHE = {}


def get_index(sources, w, h):
    if isinstance(sources, str):
        sources = [sources]
    key = (tuple(os.path.abspath(s) for s in sources), w, h)
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = Index(list(sources), w, h)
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
            sc = index.desc[short] @ qd
            i = int(np.argmax(sc))
            if best is None or sc[i] > best[0]:
                best = (float(sc[i]), int(short[i]), qc, qd, gate)
    if best is None:
        return {'status': 'empty', 'score': 0.0, 'margin': 0.0, 'cands': []}
    _, _, qc, qd, gate = best
    cs = np.where(gate, index.col @ qc, -9)
    short = np.argsort(-cs)[:max(topk * 8, 60)]
    sc = index.desc[short] @ qd
    order = short[np.argsort(-sc)]
    scores = index.desc[order] @ qd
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


def recognise(img, index):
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
        if r['status'] == 'empty':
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
