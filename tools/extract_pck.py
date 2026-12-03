#!/usr/bin/env python3
"""Pull files out of a Godot 4 .pck (the content pack the game imports).

Written against the layout the game itself validates in
game/core/android_content_pack.gd: header of 4-byte magic "GDPC", version, major,
minor, patch, flags, 8-byte base offset, then (version >= 3) an 8-byte directory
offset, then the entry count and the entries. Each entry is
  u32 path length, path bytes (NUL terminated), u64 offset, u64 size, 16-byte md5, u32 flags
with real file data at base + offset.

Usage
  python3 extract_pck.py bundled_data.pck --out /tmp/pack --match "data/common/card/"

Not yet run against a real pack: it is here so the English card faces can be pulled
out of the content pack in one command once that file is at hand.
"""

import argparse
import os
import struct
import sys


def read_entries(path):
    with open(path, 'rb') as f:
        head = f.read(40)
        if len(head) < 40 or head[:4] != b'GDPC':
            raise SystemExit('%s is not a Godot pack (magic %r)' % (path, head[:4]))
        version, major, minor, patch, flags = struct.unpack_from('<IIIII', head, 4)
        base = struct.unpack_from('<Q', head, 24)[0]
        pos = 32
        if version >= 3:
            f.seek(32)
            directory = struct.unpack('<Q', f.read(8))[0]
            pos = directory
        f.seek(pos)
        count = struct.unpack('<I', f.read(4))[0]
        entries = []
        for _ in range(count):
            plen = struct.unpack('<I', f.read(4))[0]
            raw = f.read(plen)
            name = raw.split(b'\x00', 1)[0].decode('utf-8', 'replace')
            offset, size = struct.unpack('<QQ', f.read(16))
            f.read(16)  # md5
            f.read(4)   # flags
            entries.append((name, base + offset, size))
        return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pack')
    ap.add_argument('--out', required=True)
    ap.add_argument('--match', default='', help='only entries whose path contains this substring')
    a = ap.parse_args()

    entries = read_entries(a.pack)
    print('%d entries' % len(entries))
    picked = [e for e in entries if a.match in e[0]]
    print('%d match %r' % (len(picked), a.match))
    with open(a.pack, 'rb') as f:
        for name, offset, size in picked:
            rel = name.split('res://', 1)[-1].lstrip('/')
            dest = os.path.join(a.out, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            f.seek(offset)
            with open(dest, 'wb') as g:
                g.write(f.read(size))
    print('wrote %d files under %s' % (len(picked), a.out))


if __name__ == '__main__':
    main()
