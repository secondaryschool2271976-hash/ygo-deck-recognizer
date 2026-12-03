from PIL import Image

src = Image.open('/downloads/image-100b06c3.jpg').convert('RGB')
print('src', src.size)
# the rounded square icon sits in the middle of the artwork; crop it and square it up
box = (283, 38, 748, 540)
crop = src.crop(box)
w, h = crop.size
side = max(w, h)
sq = Image.new('RGB', (side, side), (10, 12, 40))
sq.paste(crop, ((side - w) // 2, (side - h) // 2))
sq.save('/downloads/icon_square.png')
print('square', sq.size)

sizes = {'mdpi': 48, 'hdpi': 72, 'xhdpi': 96, 'xxhdpi': 144, 'xxxhdpi': 192}
base = '/downloads/ydk-recognizer/android/app/src/main/res'
import os
for d, px in sizes.items():
    os.makedirs('%s/mipmap-%s' % (base, d), exist_ok=True)
    sq.resize((px, px), Image.LANCZOS).save('%s/mipmap-%s/ic_launcher.png' % (base, d))
    # adaptive foreground: icon inside the 66% safe zone of a 108dp canvas
    fg = Image.new('RGBA', (px * 2, px * 2), (0, 0, 0, 0))
    inner = sq.resize((int(px * 2 * 0.66), int(px * 2 * 0.66)), Image.LANCZOS).convert('RGBA')
    off = (px * 2 - inner.size[0]) // 2
    fg.paste(inner, (off, off), inner)
    fg.save('%s/mipmap-%s/ic_launcher_foreground.png' % (base, d))
print('icons written')
