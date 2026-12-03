import json
import os
import sys

sys.path.insert(0, '/downloads/ydk-recognizer/android/app/src/main/python')
import recognizer as R

PACK = '/downloads/ydk-recognizer/android/app/src/main/assets/cards'
EN = '/tmp/cards_en_mini'
AR = '/tmp/spike/cards'


def run(label, sources, image):
    idx = R.Index(sources, 80, 100)
    img = R.Image.open(image).convert('RGB')
    res, cell = R.recognise(img, idx)
    cards = [r for r in res if r['status'] != 'empty']
    ok = len([r for r in cards if r['status'] == 'ok'])
    print('%-22s %-26s cell %s cards %d confident %d' % (
        label, os.path.basename(image), cell, len(cards), ok))
    return res


for image in ('/downloads/image-7cf9571b.jpg', '/downloads/image-bc123992.jpg'):
    run('en only', [EN], image)
    run('ar only', [AR], image)
    run('union (pack)', [PACK], image)
    print()
