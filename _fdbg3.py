import sys, numpy as np
sys.path.insert(0, '/downloads/ydk-recognizer')
import recognizer as R
from PIL import Image
from scipy.ndimage import uniform_filter, label, find_objects


def band_stats(path, band_top):
    img = Image.open(path).convert('RGB')
    W, H = img.size
    g = np.asarray(img.convert('L'), np.float32)
    g = g[band_top:H]
    mean = uniform_filter(g, 9)
    sq = uniform_filter(g * g, 9)
    sd = np.sqrt(np.maximum(sq - mean * mean, 0))
    tex = sd > 16
    colshare = tex.mean(axis=0)
    rowshare = tex.mean(axis=1)
    print('==', path, 'band', band_top, '..', H)
    # contiguous columns with high texture
    cols = colshare > 0.35
    runs = []
    s = None
    for i, v in enumerate(cols):
        if v and s is None:
            s = i
        if not v and s is not None:
            runs.append((s, i)); s = None
    if s is not None:
        runs.append((s, len(cols)))
    runs = [r for r in runs if r[1] - r[0] > 60]
    print('  col runs', runs[:5])
    rows = rowshare > 0.35
    rruns = []
    s = None
    for i, v in enumerate(rows):
        if v and s is None:
            s = i
        if not v and s is not None:
            rruns.append((s + band_top, i + band_top)); s = None
    if s is not None:
        rruns.append((s + band_top, len(rows) + band_top))
    print('  row runs', [r for r in rruns if r[1] - r[0] > 30][:5])
    return img, g, colshare, rowshare


img, g, cs, rs = band_stats('/downloads/image-bc123992.jpg', 560)
img2, g2, cs2, rs2 = band_stats('/downloads/image-7cf9571b.jpg', 300)

# autocorrelation of column texture profile inside the found run
def pitch(cs, lo, hi):
    v = cs[lo:hi].astype(np.float64)
    v = v - v.mean()
    ac = np.correlate(v, v, 'full')[len(v) - 1:]
    ac /= ac[0] + 1e-9
    best = max(range(20, 120), key=lambda k: ac[k] if k < len(ac) else -1)
    return best, round(float(ac[best]), 2)

print('pitch s1', pitch(cs, 110, 1030))
print('pitch s2', pitch(cs2, 0, 1080))
