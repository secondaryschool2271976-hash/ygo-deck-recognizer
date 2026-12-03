import sys, numpy as np
sys.path.insert(0, '/downloads/ydk-recognizer')
import recognizer as R
from PIL import Image

for path in ['/downloads/image-bc123992.jpg', '/downloads/image-7cf9571b.jpg']:
    img = Image.open(path).convert('RGB')
    W, H = img.size
    rgb = np.asarray(img).astype(np.int16)
    m = R.card_mask(rgb)
    comps = R.components(m)
    band_top = int(H * 0.55)
    cand = [c for c in comps if c[1] > band_top and 30 <= c[2] <= 110 and 36 <= c[3] <= 140]
    # cluster by size
    from collections import Counter
    key = Counter((round(c[2] / 4) * 4, round(c[3] / 4) * 4) for c in cand)
    print('==', path, img.size, 'cands', len(cand))
    for k, n in key.most_common(6):
        print('   size', k, 'count', n)
    best = key.most_common(1)[0][0]
    sel = [c for c in cand if abs(c[2] - best[0]) <= 6 and abs(c[3] - best[1]) <= 6]
    sel.sort(key=lambda c: c[0])
    print('   selected', len(sel))
    for c in sel[:20]:
        print('     ', c)
