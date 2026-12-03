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


def get_index(cards_dir, cache_dir='', w=None, h=None, prebuilt=''):
    """The reference table. It no longer depends on the card size on screen (the artwork
    window is taken as a fraction of the card, so one table serves every screenshot), which
    means it is built once, and the APK ships it ready-made so a phone never builds it."""
    if cache_dir:
        R.CACHE_DIR = cache_dir
    key = (cards_dir, prebuilt)
    if key not in _INDEX:
        if prebuilt and os.path.exists(prebuilt):
            _INDEX[key] = R.load_prebuilt(prebuilt, cards_dir)
        else:
            _INDEX[key] = R.Index([cards_dir], R.INDEX_SIZE[0], R.INDEX_SIZE[1],
                                  cache_dir=cache_dir or None)
    return _INDEX[key]


def run(image_path, cards_dir, cache_dir='', prebuilt=''):
    import time
    t0 = time.time()
    try:
        img = R.Image.open(image_path).convert('RGB')
        # find the grid first so the index is built once, at the size actually on screen,
        # and so the detector runs a single time per picture
        cells, geom = R.find_grid_v3(img)
        if cells:
            index = get_index(cards_dir, cache_dir, prebuilt=prebuilt)
            results, cell = R.recognise(img, index, grid=(cells, geom))
        else:
            index = get_index(cards_dir, cache_dir, prebuilt=prebuilt)
            results, cell = R.recognise(img, index)
        cards = [r for r in results if r['status'] != 'empty']
        payload = {
            'ok': True,
            'cell': [int(cell[0]), int(cell[1])],
            'image': [img.size[0], img.size[1]],
            'index_size': int(len(index.pwd)),
            'cells': len(results),
            'seconds': round(time.time() - t0, 2),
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
                'x': int(r['x']), 'y': int(r['y']), 'w': int(r['w']), 'h': int(r['h']),
                'margin': round(float(r.get('margin', 0.0)), 3),
                'alts': [c['pwd'] for c in cands[1:3]],
                'cands': [{'pwd': c['pwd'], 'score': round(float(c['score']), 3), 'file': c.get('file', '')}
                          for c in cands[:3]],
                'pool': [c['pwd'] for c in cands[:5]],
            })
        return json.dumps(payload)
    except Exception as exc:  # the app shows this instead of crashing
        import traceback
        return json.dumps({'ok': False, 'error': '%s: %s' % (type(exc).__name__, exc),
                           'trace': traceback.format_exc()[-1500:]})


# ---------------------------------------------------------------- AI escalation
# Only used for images the offline matcher cannot settle. The whole screenshot goes to the
# vision model in one request: cutting uncertain cells out and sending a contact sheet looked
# tidier, but on exactly the images that need help the grid coordinates are the part that is
# wrong, so the crops showed panel text instead of cards.

import re  # noqa: E402


def ai_prompt():
    return (
        'This is a screenshot of a Yu-Gi-Oh deck screen from a game. Read the cards it shows '
        'and reply with JSON only, no prose, in this shape: '
        '{"main": ["Card Name", ...], "extra": ["Card Name", ...], "side": ["Card Name", ...]}. '
        'Give each card its English name exactly as printed on the card, in reading order '
        '(left to right, top to bottom), and repeat a card once for every copy you can see. '
        'The small deck in the box labelled FUSION DECK is the extra deck. Use null for a slot '
        'you cannot read.'
    )


def _norm(name):
    n = (name or '').lower()
    n = re.sub(r'[^a-z0-9 ]+', ' ', n)
    return re.sub(r'\s+', ' ', n).strip()


def _name_table(names_path):
    names = json.load(open(names_path, encoding='utf-8'))
    by_name = {}
    for pwd, entry in names.items():
        for val in entry.values():
            key = _norm(val)
            if key:
                by_name.setdefault(key, []).append(pwd)
    return by_name


def _lookup(by_name, name):
    """Passwords for a card name as the model wrote it: exact after normalising, else a close
    spelling (apostrophes, hyphens, a dropped word are the usual differences)."""
    key = _norm(name)
    if key in by_name:
        return by_name[key]
    import difflib
    near = difflib.get_close_matches(key, list(by_name), n=1, cutoff=0.88)
    return by_name[near[0]] if near else []


def merge_ai(cards_json, answer_text, names_path):
    """Use the model's names to settle only what the offline pass could not.

    The offline result stays: every confident card keeps the password the matcher found, and
    the model never overwrites it (about 40% of the pack's cards have no English name in the
    bundled database, so a name-based deck silently loses them). The model's main list is in
    reading order, so it lines up with the offline slots only if the counts agree, and it is
    trusted for the uncertain slots only if it also agrees with the offline answer on the
    confident ones. Even then a name is accepted for a slot only if that card is among the
    slot's own top five candidates. Side and extra decks, which the offline pass does not
    read, are taken from the model."""
    cards = json.loads(cards_json)
    by_name = _name_table(names_path)
    names = json.load(open(names_path, encoding='utf-8'))
    text = answer_text or ''
    start, end = text.find('{'), text.rfind('}')
    deck = {}
    if start >= 0 and end > start:
        try:
            deck = json.loads(text[start:end + 1])
        except Exception:
            deck = {}
    ai_main = deck.get('main') or []
    main_idx = [i for i, c in enumerate(cards) if c.get('zone') == 'main']
    aligned = len(ai_main) == len(main_idx)
    agree = total = 0
    if aligned:
        for k, i in enumerate(main_idx):
            c = cards[i]
            ent = names.get(c.get('pwd'))
            if c.get('status') == 'ok' and ent and ai_main[k]:
                total += 1
                if _norm(next(iter(ent.values()))) == _norm(ai_main[k]):
                    agree += 1
    trusted = aligned and total >= 5 and agree >= 0.8 * total
    resolved = {}
    if trusted:
        for k, i in enumerate(main_idx):
            c = cards[i]
            if c.get('status') == 'ok' or not ai_main[k]:
                continue
            pool = set(c.get('pool') or [])
            hits = [h for h in _lookup(by_name, ai_main[k]) if h in pool]
            if len(hits) == 1:
                resolved[str(i)] = hits[0]
    extra, side, unresolved = [], [], []
    for src, dst in (('extra', extra), ('side', side)):
        for name in (deck.get(src) or []):
            hits = _lookup(by_name, name) if name else []
            if len(hits) > 1:
                # same name under two passwords: prefer the ones the card pack knows
                known = set()
                for ix in _INDEX.values():
                    known |= set(str(p) for p in ix.pwd)
                hits = [h for h in hits if h in known][:1] or hits[:0]
            if len(hits) == 1:
                dst.append(hits[0])
            else:
                unresolved.append({'zone': src, 'name': str(name or '')})
    return json.dumps({'ok': True, 'aligned': aligned, 'agree': agree, 'checked': total,
                       'trusted': trusted, 'resolved': resolved, 'extra': extra, 'side': side,
                       'unresolved': unresolved,
                       'uncertain_left': len([c for c in cards if c.get('status') != 'ok']) - len(resolved)})


def apply_ai_deck(answer_text, names_path):
    """Turn the model's deck listing into a .ydk. Names it cannot map to a password are
    reported back so the app can show them."""
    by_name = _name_table(names_path)
    text = answer_text or ''
    start, end = text.find('{'), text.rfind('}')
    deck = {}
    if start >= 0 and end > start:
        try:
            deck = json.loads(text[start:end + 1])
        except Exception:
            deck = {}
    zones = {'main': [], 'fusion': [], 'side': []}
    unresolved = []
    for src, dst in (('main', 'main'), ('extra', 'fusion'), ('side', 'side')):
        for name in (deck.get(src) or []):
            if not name:
                unresolved.append({'zone': dst, 'name': ''})
                continue
            hits = _lookup(by_name, name)
            if len(hits) == 1:
                zones[dst].append(hits[0])
            else:
                unresolved.append({'zone': dst, 'name': str(name)})
    out = ['#created by Deck', '#main'] + zones['main']
    out += ['#extra'] + zones['fusion']
    out += ['!side'] + zones['side']
    return json.dumps({'ok': True, 'ydk': '\n'.join(out) + '\n',
                       'counts': {k: len(v) for k, v in zones.items()},
                       'unresolved': unresolved})
