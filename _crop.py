from PIL import Image
im = Image.open('/downloads/image-bc123992.jpg').convert('RGB')
print(im.size)
crop = im.crop((0, 520, im.size[0], im.size[1]))
crop = crop.resize((crop.size[0] * 2, crop.size[1] * 2), Image.LANCZOS)
crop.save('/downloads/fusion_band.png')
print('saved', crop.size)
