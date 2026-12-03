#!/usr/bin/env python3
"""Build the reference pack the Android app carries inside the APK.

Takes the two face sets (English mini faces from data/common/mini/, Arabic faces from
data/common/card/ or the arabic_cards.zip) and writes one flat folder of small JPEGs plus a
manifest. Each file is named <lang>_<password>.jpg so the matcher can tell the face sets
apart, and the JPEGs are small enough (50x72) that the whole pack stays a few megabytes.

    python3 tools/build_pack.py --en /tmp/cards_en_mini --ar /tmp/spike/cards \
        --out android/app/src/main/assets/cards
"""
import argparse
import json
import os

from PIL import Image

SIZE = (50, 72)
QUALITY = 88


def add_folder(folder, lang, out_dir, seen):
    n = 0
    for name in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in ('.webp', '.jpg', '.jpeg', '.png'):
            continue
        digits = ''.join(ch for ch in stem if ch.isdigit())
        if not digits:
            continue
        if not stem.lower().startswith('ad_') and len(digits) != 8:
            continue
        pwd = digits.zfill(8)
        key = (lang, pwd)
        if key in seen:
            continue
        seen.add(key)
        im = Image.open(os.path.join(folder, name)).convert('RGB').resize(SIZE, Image.LANCZOS)
        im.save(os.path.join(out_dir, '%s_%s.jpg' % (lang, pwd)), 'JPEG', quality=QUALITY, optimize=True)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--en', default='')
    ap.add_argument('--ar', default='')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seen = set()
    counts = {}
    if args.en:
        counts['en'] = add_folder(args.en, 'en', args.out, seen)
    if args.ar:
        counts['ar'] = add_folder(args.ar, 'ar', args.out, seen)
    total = sum(counts.values())
    with open(os.path.join(args.out, 'manifest.json'), 'w') as f:
        json.dump({'counts': counts, 'total': total, 'size': list(SIZE)}, f, indent=2)
    size = sum(os.path.getsize(os.path.join(args.out, f)) for f in os.listdir(args.out))
    print('wrote %d faces %s, %.1f MB' % (total, counts, size / 1e6))


if __name__ == '__main__':
    main()
