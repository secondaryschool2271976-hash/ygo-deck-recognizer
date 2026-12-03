"""Bridge between the Android app and the matcher.

The app hands over the path of the picked screenshot and the folder where the bundled card
pack was extracted. Everything happens on the device: no network, no server.

`run` returns a JSON string so the Java side needs no Python types:

    {"ok": true, "cell": [80, 98], "cards": [{row, col, zone, status, pwd, lang, score,
     margin, name_candidates}], "confident": 41, "uncertain": 1, "ydk": "..."}
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import recognizer as R  # noqa: E402


def _ydk_text(results):
    zones = {z: [] for z in R.ZONES}
    for r in results:
        if r['status'] != 'ok':
            continue
        zones[R.ZONES[min(r.get('zone', 0), 2)]].append(r['cands'][0]['pwd'] if r['cands'] else '')
    out = ['#created by Deck', '#main']
    out += zones['main']
    out.append('#extra')
    out += zones['fusion']
    out.append('!side')
    out += zones['side']
    return '\n'.join(out) + '\n'


_INDEX = {}


def get_index(cards_dir):
    """Building the index means decoding every reference face, so keep it for the life of
    the process: a second recognition is then instant."""
    if cards_dir not in _INDEX:
        _INDEX[cards_dir] = R.Index([cards_dir], 80, 100)
    return _INDEX[cards_dir]


def run(image_path, cards_dir):
    try:
        index = get_index(cards_dir)
        img = R.Image.open(image_path).convert('RGB')
        results, cell = R.recognise(img, index)
        cards = [r for r in results if r['status'] != 'empty']
        payload = {
            'ok': True,
            'cell': [int(cell[0]), int(cell[1])],
            'image': [img.size[0], img.size[1]],
            'index_size': int(len(index.pwd)),
            'confident': len([r for r in cards if r['status'] == 'ok']),
            'uncertain': len([r for r in cards if r['status'] == 'uncertain']),
            'ydk': _ydk_text(results),
            'cards': [],
        }
        for r in sorted(cards, key=lambda r: (r.get('zone', 0), r['row'], r['col'])):
            cands = r.get('cands') or []
            payload['cards'].append({
                'row': int(r['row']),
                'col': int(r['col']),
                'zone': R.ZONES[min(r.get('zone', 0), 2)],
                'status': r['status'],
                'pwd': cands[0]['pwd'] if cands else '',
                'lang': cands[0].get('lang', '') if cands else '',
                'score': round(float(cands[0]['score']), 3) if cands else 0.0,
                'margin': round(float(r.get('margin', 0.0)), 3),
                'alts': [c['pwd'] for c in cands[1:3]],
            })
        return json.dumps(payload)
    except Exception as exc:  # the app shows this instead of crashing
        import traceback
        return json.dumps({'ok': False, 'error': '%s: %s' % (type(exc).__name__, exc),
                           'trace': traceback.format_exc()[-1500:]})
