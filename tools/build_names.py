#!/usr/bin/env python3
"""Build the password -> card name table the AI section needs to turn a model's answer
("Dark Hole") back into a password the .ydk understands.

Source: data/common/db/cards.json inside the game's content pack.

    python3 tools/build_names.py /tmp/db2/data/common/db/cards.json \
        --out android/app/src/main/assets/names.json
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('db')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cards = json.load(open(a.db, encoding='utf-8'))
    out = {}
    for c in cards:
        pwd = str(c.get('password') or '').zfill(8)
        if len(pwd) != 8 or not pwd.isdigit():
            continue
        names = c.get('names') or {}
        entry = {}
        for key in ('eng', 'ara'):
            if names.get(key):
                entry[key] = names[key]
        if entry:
            out[pwd] = entry
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
    langs = {}
    for v in out.values():
        for k in v:
            langs[k] = langs.get(k, 0) + 1
    print('wrote %d cards with names %s' % (len(out), langs))


if __name__ == '__main__':
    main()
