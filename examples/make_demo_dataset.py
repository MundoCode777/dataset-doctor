"""Builds a small synthetic dataset with planted problems, to try dataset-doctor.

Usage: python make_demo_dataset.py demo_dataset
"""
import os, sys, numpy as np
from PIL import Image, ImageFilter
root = sys.argv[1]
rng = np.random.default_rng(0)
def leaf(seed, size=(320,240), tint=(60,140,60)):
    r = np.random.default_rng(seed)
    a = np.zeros((size[1], size[0], 3), np.float32) + tint
    for _ in range(25):
        x, y, rad = r.integers(0,size[0]), r.integers(0,size[1]), r.integers(5,40)
        yy, xx = np.ogrid[:size[1], :size[0]]
        m = (xx-x)**2 + (yy-y)**2 < rad**2
        a[m] = r.integers(0,255,3)
    return Image.fromarray(a.clip(0,255).astype(np.uint8))
def save(img, *p, fmt=None):
    path = os.path.join(root, *p); os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, fmt)
k = 0
# train/test with classes (sizes differ on purpose: "sanas" is a resolution shortcut)
for cls, count, size in (("sigatoka", 60, (320,240)), ("Black_ Sigatoka", 12, (320,240)), ("sanas", 40, (640,480))):
    for i in range(count):
        k += 1
        img = leaf(k, size)
        split = "test" if i % 5 == 0 else "train"
        save(img, split, cls, f"img_{k}.jpg")
# leak: copy of a train image into test (resized) and mirrored copy
src = leaf(1, (320,240))
save(src.resize((300,225)), "test", "sigatoka", "leak_resized.jpg")
save(src.transpose(Image.FLIP_LEFT_RIGHT), "test", "sigatoka", "leak_mirror.jpg")
# label conflict: same image in sanas
save(leaf(2, (320,240)), "train", "sanas", "conflict.jpg")
# exact duplicate
import shutil
shutil.copy(os.path.join(root,"train","sigatoka","img_3.jpg"), os.path.join(root,"train","sigatoka","img_3 (copia).jpg"))
# corrupt + empty + wrong ext
open(os.path.join(root,"train","sanas","roto.jpg"),"wb").write(b"\xff\xd8\xff garbage")
open(os.path.join(root,"train","sanas","vacio.png"),"wb").close()
save(leaf(999,(320,240)), "train", "sanas", "en_realidad_png.jpg", fmt="PNG")
# tiny + dark + blurry
save(leaf(1000,(40,30)), "train", "sigatoka", "tiny.jpg")
save(Image.new("RGB",(320,240),(5,5,5)), "train", "sigatoka", "dark.jpg")
save(leaf(1001).filter(ImageFilter.GaussianBlur(12)), "train", "sigatoka", "blur.jpg")
# code folder to skip
os.makedirs(os.path.join(root,"node_modules","x"), exist_ok=True)
save(leaf(5), "node_modules", "x", "icon.png")
print("ok")
# leakage: rotated copy of a test image placed in train
src_test = os.path.join(root, "test", "sigatoka", "img_1.jpg")
Image.open(src_test).rotate(90, expand=True).save(os.path.join(root, "train", "sigatoka", "leak_rot.jpg"))
