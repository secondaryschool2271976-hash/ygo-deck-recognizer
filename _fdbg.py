import sys, numpy as np
sys.path.insert(0, '/downloads/ydk-recognizer')
import recognizer as R
from PIL import Image
img = Image.open('/downloads/image-bc123992.jpg').convert('RGB')
rgb = np.asarray(img).astype(np.int16)
m = R.card_mask(rgb)
comps = R.components(m)
W, H = img.size
low = [c for c in comps if c[1] > H * 0.62]
print('total comps', len(comps), 'bottom', len(low))
for c in sorted(low, key=lambda c: (c[1], c[0]))[:30]:
    print(c)
