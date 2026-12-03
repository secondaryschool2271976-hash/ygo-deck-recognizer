import sys
sys.path.insert(0, '/downloads/ydk-recognizer')
import recognizer as R
from PIL import Image

PACK = '/downloads/ydk-recognizer/android/app/src/main/assets/cards'
idx = R.Index([PACK], 80, 100)
orig = R.components
for im in ['/downloads/image-bc123992.jpg', '/downloads/image-7cf9571b.jpg']:
    img = Image.open(im).convert('RGB')
    R.components = orig
    c1, g1 = R.find_grid_v2(img)
    R.components = R._components_runs
    c2, g2 = R.find_grid_v2(img)
    print(im.split('/')[-1], 'scipy', None if c1 is None else len(c1), g1,
          '| runs', None if c2 is None else len(c2), g2)
    for label, fn in (('scipy', orig), ('runs', R._components_runs)):
        R.components = fn
        res, cell = R.recognise(img, idx)
        cards = [r for r in res if r['status'] != 'empty']
        print('   ', label, 'cell', cell, 'cards', len(cards),
              'conf', len([r for r in cards if r['status'] == 'ok']))
    R.components = orig
