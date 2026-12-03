import sys
sys.path.insert(0, '/downloads/ydk-recognizer/android/app/src/main/python')
import recognizer as R

PACK = '/downloads/ydk-recognizer/android/app/src/main/assets/cards'
img = R.Image.open('/downloads/image-7cf9571b.jpg').convert('RGB')
cells, geom = R.find_cells(img, PACK)
print('find_cells', None if cells is None else len(cells), geom)
fw, fh, pitchx, pitchy = geom
probe = cells[::max(1, len(cells) // 6)][:6]
rows = []
for w in range(int(fw * 0.95), int(fw * 1.35) + 1, 2):
    for h in range(int(fh * 0.95), int(fh * 1.35) + 1, 3):
        idx = R.get_index([PACK], w, h)
        tot = sum(R.match_cell(img, c, idx, w, h, offsets=(0,))['score'] for c in probe)
        rows.append((round(tot, 2), w, h))
rows.sort(reverse=True)
for r in rows[:8]:
    print(r)
