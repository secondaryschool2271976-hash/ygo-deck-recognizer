# ydk-from-screenshot

Turn a screenshot of a Yu-Gi-Oh deck screen into a `.ydk` deck file you can import in the
Power of Chaos remake (deck editor -> "Import .YDC/.YDK files from device").

No network, no model: numpy + Pillow (+ scipy). One file, `recognizer.py`.

## Status

- Slot detection: works. The card grid (main deck, fusion row) is found automatically and
  handles both the full size screenshot and the half-scale one.
- Card identity: **not working yet** against the card art pack bundled with the game
  (`arabic_cards.zip`, `ad_<password>.webp`). On the two test screenshots the best artwork
  score for a cell is 0.45-0.56 with several cards tied, and an exhaustive sweep of the
  artwork window tops out at 0.19, where a correct match in this pipeline scores about 0.9.
  The screenshots show English card faces with a different face layout than the bundled
  Arabic renders, so the index has to be built from the image set those screenshots actually
  use. Until that is settled the tool abstains instead of guessing.

## Usage

```
python3 recognizer.py --index <card image folder> --image screenshot.png --out deck.ydk
python3 recognizer.py --index <arabic folder> --index <english folder> --image shot.png --out deck.ydk
python3 recognizer.py --index <card image folder> --selftest 30
```

`--index` is a folder of card images named by password (`89631139.png`, `ad_89631139.webp`).
Repeat it to give several face sets: the index is the union of all of them, every reference
keeps its password and its face language, and every cell is matched against all references at
once. So one screenshot may hold Arabic-faced cards, English-faced cards, or a mix of both, and
nothing in the pipeline assumes one language per image. A folder whose filenames do not say the
language can be tagged explicitly: `--index en:/path/to/classic_cards`.

`--selftest N` renders N cards from the index, jitters and compresses them, and reports exact /
wrong / abstained so you can see the matcher's accuracy on ideal input.

### Building the index folders

Arabic faces, from the repo's own pack:

```
mkdir cards_ar && cd cards_ar
unzip ../game/assets/cards/arabic_cards.zip 'ad_*.webp'
```

English (classic) faces, from the game data the app already uses: `data/common/card/`
inside `bundled_data.pck` (the content pack the launcher builds and the app imports), or the
same folder inside the converted `PoC Data` directory. Copy it next to the Arabic folder and
pass both with two `--index` flags. The app picks the face per card by `card_style`, so both
sets use the same 8-digit passwords and the deck file is identical either way.

## Outputs

| file | what it is |
| --- | --- |
| `deck.ydk` | `#main` / `#extra` / `!side`, one 8-digit password per line |
| `deck.ydk.report.txt` | every detected cell: row, col, zone, status, best match, top-3 candidates, margin, then a `FIX THESE BY HAND` list |
| `deck.ydk.debug.png` | the screenshot with detected cells drawn (green = confident, amber = uncertain) |

Low-confidence cells are never guessed into the deck silently: they are listed in the report
by row/column so they can be fixed by hand. There is no fix-up UI.

## Limits

- Card names at deck-screen scale are about 7 px tall; OCR is useless there, so matching is
  closed-set over the index folder only.
- A card that is not in the index cannot be recognised, only abstained on.
- Face sets are not interchangeable artwork: the app's English faces crop the artwork window
  tighter than the Arabic renders and than public card scans, so each face set needs its own
  references in the index. A cell is only confident against the set it was rendered from.
- Grid detection wants at least three rows of cards; a very short strip of thumbnails can
  fail to lock on.
- On-screen thumbnails are squashed to about 0.8 aspect, so the reference images are resized
  to the on-screen cell, not the other way round.
