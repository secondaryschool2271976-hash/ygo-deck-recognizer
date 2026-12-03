import sys
sys.path.insert(0, '/downloads/ydk-recognizer')
import numpy as np
import recognizer as R
from PIL import Image


def old_components(mask):
    """The previous pure-python fallback: 8-connected per-pixel flood fill (what shipped)."""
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


PACK = '/downloads/ydk-recognizer/android/app/src/main/assets/cards'
idx = R.Index([PACK], 80, 100)
for im in ['/downloads/image-7cf9571b.jpg', '/downloads/image-bc123992.jpg']:
    img = Image.open(im).convert('RGB')
    for label, fn in (('old 8-conn fallback', old_components), ('new 4-conn runs', R._components_runs)):
        R.components = fn
        cells, geom = R.find_grid_v2(img)
        res, cell = R.recognise(img, idx)
        cards = [r for r in res if r['status'] != 'empty']
        print('%-22s %-14s v2 cells %-5s cells %-3d conf %d' % (
            im.split('/')[-1], label, None if cells is None else len(cells),
            len(cards), len([r for r in cards if r['status'] == 'ok'])))
