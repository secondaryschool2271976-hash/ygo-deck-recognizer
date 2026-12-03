# ydk-from-screenshot

Turn a screenshot of a Yu-Gi-Oh deck screen into a `.ydk` deck file you can import in the
Power of Chaos remake (deck editor -> "Import .YDC/.YDK files from device").

No network, no model: numpy + Pillow (+ scipy). One file, `recognizer.py`.

## Status

Tested on two screenshots of the game's deck screen, both English faces, indexed against the
English mini faces from `data/common/mini/` in the game's content pack (733 cards).

- Slot detection: works on both layouts. The card grid is found automatically, and a
  half-scale screenshot (39x49 thumbnails) is handled as well as the full-size one (80x98).
- Card identity, full-size screenshot: 42 cells, 41 confident, 1 uncertain. Spot-checked by
  hand against the screenshot and correct, including the duplicate counts.
- Card identity, half-scale screenshot: 44 cells, 25 confident, 19 uncertain. At 39x49 the
  JPEG artifacts eat most of the artwork detail, so the matcher abstains on over half the
  cells. Row and column labels in that report are unreliable because the lattice clusters
  badly at that scale.
- Fusion row: detected, but its matching is switched off (`YDK_FUSION_ROW=1` turns it on).
  The row finder locks onto inner detail instead of card centres and produced confident
  matches that were wrong, so by default those cells are left out rather than guessed.
- Only cards with a confident match go into the deck file. Everything else is listed in the
  report under `FIX THESE BY HAND`.

## What actually matches

The deck screen draws the small faces from `data/common/mini/<password>.webp` (50x72), not the
full faces in `data/common/card/`. Build the index from `mini`. The setcode-to-password map is
`data/common/db/cards.json` in the pack: its `image` field (for example `LON055.bmp`) maps to
the `password` field, and the face file is named `<password>.webp`.

At 80 px thumbnails, high-pass artwork descriptors score barely above chance. A coarse
16x16 grey layout plus a 6x6 colour layout of the art window scores 0.6-0.77 for a correct
match with clear margins, and that is what `recognizer.py` uses. The drawn grid also sits
about 12 px to the right of the boxes the frame mask finds, so the whole lattice is slid to
the best-scoring offset before matching.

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

## Android app

`android/` holds the phone app, also called Deck: pick a deck screenshot from the gallery, the
matcher runs on the device, and the result can be shared as `deck.ydk`.

- The Python matcher is packaged with Chaquopy, so `recognizer.py` stays the single source of
  truth and the phone runs exactly the code validated on the desktop.
- The card pack in `android/app/src/main/assets/cards/` is built by `tools/build_pack.py`
  (733 English + 1390 Arabic faces, 4.9 MB). It is extracted to app storage on first run.
- Launcher icons are generated from the artwork by `tools/make_icons.py`.

Build:

```
cd android
echo "sdk.dir=/path/to/android-sdk" > local.properties
JAVA_HOME=/path/to/jdk17 ./gradlew assembleDebug
```

Needs JDK 17 and Android SDK 34. The build downloads numpy and Pillow for Android through
Chaquopy, so the first build needs a network connection; the app itself does not.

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
