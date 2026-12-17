"""Builds a small synthetic dataset with planted problems, to try dataset-doctor.

Usage:
    python make_demo_dataset.py demo_dataset            # class folders (train/test/<class>)
    python make_demo_dataset.py demo_csv --csv          # flat folder + labels.csv

The images are random shapes; the classes ("cat", "Cats_ RESIZED", "dog") are just
names. Planted problems: a test image copied into test (resized, mirrored) and into
train (rotated), the same image under two classes, an exact duplicate, a corrupt
file, an empty file, a PNG saved as .jpg, a tiny, a dark and a blurry image, two
look-alike class names, a class with a different resolution (shortcut), class
imbalance, and a code folder that must be skipped.
"""
import csv
import os
import shutil
import sys

import numpy as np
from PIL import Image, ImageFilter


def shapes(seed, size=(320, 240)):
    r = np.random.default_rng(seed)
    a = np.zeros((size[1], size[0], 3), np.float32) + r.integers(40, 200, 3)
    yy, xx = np.ogrid[:size[1], :size[0]]
    for _ in range(25):
        x, y, rad = r.integers(0, size[0]), r.integers(0, size[1]), r.integers(5, 40)
        a[(xx - x) ** 2 + (yy - y) ** 2 < rad ** 2] = r.integers(0, 255, 3)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "demo_dataset"
    flat = "--csv" in sys.argv
    rows = []

    def path_for(split, cls, name):
        if flat:
            rows.append((f"images/{name}", cls, split))
            return os.path.join(root, "images", name)
        return os.path.join(root, split, cls, name)

    def save(img, split, cls, name, fmt=None):
        p = path_for(split, cls, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        img.save(p, fmt)
        return p

    k = 0
    first = {}
    for cls, count, size in (("cat", 60, (320, 240)), ("Cats_ RESIZED", 12, (320, 240)),
                             ("dog", 40, (640, 480))):  # "dog" = resolution shortcut
        for i in range(count):
            k += 1
            split = "test" if i % 5 == 0 else "train"
            p = save(shapes(k, size), split, cls, f"img_{k}.jpg")
            first.setdefault((cls, split), []).append(p)

    src = Image.open(first[("cat", "test")][0])
    save(src.resize((300, 225)), "test", "cat", "leak_resized.jpg")
    save(src.transpose(Image.FLIP_LEFT_RIGHT), "test", "cat", "leak_mirror.jpg")
    save(src.rotate(90, expand=True), "train", "cat", "leak_rotated.jpg")    # leakage
    shutil.copy(first[("cat", "train")][0],
                path_for("train", "dog", "same_as_a_cat.jpg"))              # label conflict
    shutil.copy(first[("cat", "train")][1],
                path_for("train", "cat", "img_copy.jpg"))                   # exact duplicate
    with open(path_for("train", "dog", "broken.jpg"), "wb") as f:
        f.write(b"\xff\xd8\xff not really a jpeg")
    open(path_for("train", "dog", "empty.png"), "wb").close()
    save(shapes(999), "train", "dog", "actually_png.jpg", fmt="PNG")
    save(shapes(1000, (40, 30)), "train", "cat", "tiny.jpg")
    save(Image.new("RGB", (320, 240), (5, 5, 5)), "train", "cat", "dark.jpg")
    save(shapes(1001).filter(ImageFilter.GaussianBlur(12)), "train", "cat", "blurry.jpg")
    os.makedirs(os.path.join(root, "node_modules", "pkg"), exist_ok=True)
    shapes(5).save(os.path.join(root, "node_modules", "pkg", "icon.png"))  # must be skipped

    if flat:
        with open(os.path.join(root, "labels.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["filename", "label", "split"])
            w.writerows(rows)
    print(f"Demo dataset written to {root}")


if __name__ == "__main__":
    main()
