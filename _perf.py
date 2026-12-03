import sys
import time

sys.path.insert(0, '/downloads/ydk-recognizer')
import recognizer as R

PACK = '/downloads/ydk-recognizer/android/app/src/main/assets/cards'

t0 = time.time()
idx = R.Index([PACK], 80, 100)
t1 = time.time()
print('index build %.2fs (%d refs)' % (t1 - t0, len(idx.pwd)))

img = R.Image.open('/downloads/image-bc123992.jpg').convert('RGB')
t2 = time.time()
res, cell = R.recognise(img, idx)
t3 = time.time()
cards = [r for r in res if r['status'] != 'empty']
print('recognise %.2fs  cell %s  cards %d conf %d' % (
    t3 - t2, cell, len(cards), len([r for r in cards if r['status'] == 'ok'])))

t4 = time.time()
cells, geom = R.find_grid_v2(img)
t5 = time.time()
print('find_grid_v2 %.2fs' % (t5 - t4))
w, h = int(geom[0]), int(geom[1])
t6 = time.time()
out = R._match_grid(img, cells, idx, w, h, 0)
t7 = time.time()
print('match grid %.2fs for %d cells' % (t7 - t6, len(cells)))
