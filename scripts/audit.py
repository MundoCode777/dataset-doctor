#!/usr/bin/env python3
"""dataset-doctor: audit an image-classification dataset folder.

Read-only: it never moves, renames or deletes anything. It writes a report
folder (report.md, report.html, findings.json, images.csv, duplicates.csv and,
on request, splits.csv).

Usage:
    python audit.py <dataset_folder> [--out DIR] [--lang es|en] [--threshold 6]
                    [--exclude NAME ...] [--make-split 70,15,15] [--workers N]

Only needs Pillow and numpy.
"""
import argparse
import base64
import csv
import difflib
import hashlib
import io
import json
import os
import re
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
warnings.simplefilter("ignore", Image.DecompressionBombWarning)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".jfif"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "env", ".idea",
             ".vscode", "site-packages", ".ipynb_checkpoints", ".claude", ".github"}
SPLIT_NAMES = {
    "train": "train", "training": "train", "entrenamiento": "train", "trainset": "train",
    "val": "val", "valid": "val", "validation": "val", "validacion": "val",
    "validación": "val", "dev": "val",
    "test": "test", "testing": "test", "prueba": "test", "pruebas": "test", "testset": "test",
}
FORMAT_EXT = {"JPEG": {".jpg", ".jpeg", ".jfif"}, "MPO": {".jpg", ".jpeg"}, "PNG": {".png"},
              "BMP": {".bmp"}, "GIF": {".gif"}, "TIFF": {".tif", ".tiff"}, "WEBP": {".webp"}}
NOISE_TOKENS = {"resized", "resize", "images", "image", "imgs", "img", "raw", "data", "dataset",
                "final", "new", "copy", "copia", "clean", "fotos", "imagenes", "imágenes"}
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# ----------------------------------------------------------------- texts
T = {
    "es": {
        "title": "Diagnóstico del dataset", "root": "Carpeta", "images": "Imágenes",
        "classes": "Clases", "splits": "Particiones", "none": "ninguna (todo junto)",
        "score": "Salud del dataset (orientativo)", "summary": "Resumen",
        "sev_crit": "CRÍTICO", "sev_warn": "ATENCIÓN", "sev_info": "INFO",
        "corrupt": "Archivos ilegibles o vacíos",
        "ext": "Extensión que no coincide con el formato real",
        "exact": "Duplicados exactos (mismo archivo byte a byte)",
        "near": "Casi duplicados (misma foto redimensionada, recomprimida, girada o espejada)",
        "leak": "Fuga entre particiones (la misma imagen en train y en val/test)",
        "conflict": "Conflicto de etiqueta (la misma imagen en clases distintas)",
        "balance": "Balance de clases", "names": "Nombres de clase sospechosamente parecidos",
        "shortcut": "Atajos: rasgos que delatan la clase sin mirar el contenido",
        "quality": "Calidad de imagen (pequeñas, borrosas, muy oscuras o claras)",
        "groups": ("grupo", "grupos"), "files": ("archivo", "archivos"), "ratio": "relación mayor/menor",
        "few": "clases con muy pocas imágenes", "nosplit":
            "No hay carpetas train/val/test. Si divides al azar, los duplicados y casi duplicados "
            "pueden caer en lados distintos e inflar la precisión. Usa --make-split para "
            "una división que mantiene juntos los grupos de duplicados.",
        "ok": "Sin problemas", "class": "Clase", "split": "Partición", "count": "Cantidad",
        "kind_exact": "exacto", "kind_near": "similar", "gallery": "Grupos de ejemplo",
        "small": "muy pequeñas", "blurry": "posiblemente borrosas", "dark": "muy oscuras",
        "bright": "muy claras", "modes": "Modos de color", "sizes": "Resoluciones más comunes",
        "skipped": "Carpetas ignoradas (código, entornos, etc.)",
        "dominant": "es {share:.0%} {feat}={val}, pero solo {other:.0%} del resto lo es",
        "luma": "brillo medio {c:.0f} frente a {o:.0f} del resto",
        "files_listed": "Lista completa en duplicates.csv / images.csv",
        "time": "Tiempo", "redundant": "Redundantes dentro de la misma clase",
        "possible": "Posibles casi duplicados (revisar a ojo, no cuentan en la puntuación)",
        "pairs": ("par", "pares"),
        "csv": "Etiquetas del CSV",
        "csv_fmt": "{images_without_label} imágenes sin etiqueta · {rows_without_image} filas sin imagen",
    },
    "en": {
        "title": "Dataset diagnosis", "root": "Folder", "images": "Images",
        "classes": "Classes", "splits": "Splits", "none": "none (all together)",
        "score": "Dataset health (indicative)", "summary": "Summary",
        "sev_crit": "CRITICAL", "sev_warn": "WARNING", "sev_info": "INFO",
        "corrupt": "Unreadable or empty files",
        "ext": "Extension does not match real format",
        "exact": "Exact duplicates (byte-identical files)",
        "near": "Near duplicates (same photo resized, recompressed, rotated or mirrored)",
        "leak": "Split leakage (same image in train and val/test)",
        "conflict": "Label conflict (same image in different classes)",
        "balance": "Class balance", "names": "Suspiciously similar class names",
        "shortcut": "Shortcuts: traits that reveal the class without looking at the subject",
        "quality": "Image quality (tiny, blurry, very dark or bright)",
        "groups": ("group", "groups"), "files": ("file", "files"), "ratio": "largest/smallest ratio",
        "few": "classes with very few images", "nosplit":
            "No train/val/test folders. A random split can put duplicates and near duplicates "
            "on different sides and inflate accuracy. Use --make-split for a split that keeps "
            "duplicate groups together.",
        "ok": "No issues", "class": "Class", "split": "Split", "count": "Count",
        "kind_exact": "exact", "kind_near": "similar", "gallery": "Example groups",
        "small": "tiny", "blurry": "possibly blurry", "dark": "very dark",
        "bright": "very bright", "modes": "Color modes", "sizes": "Most common resolutions",
        "skipped": "Ignored folders (code, environments, etc.)",
        "dominant": "is {share:.0%} {feat}={val}, but only {other:.0%} of the rest is",
        "luma": "mean brightness {c:.0f} vs {o:.0f} for the rest",
        "files_listed": "Full list in duplicates.csv / images.csv",
        "time": "Time", "redundant": "Redundant within the same class",
        "possible": "Possible near duplicates (check by eye, not counted in the score)",
        "pairs": ("pair", "pairs"),
        "csv": "CSV labels",
        "csv_fmt": "{images_without_label} images without a label · {rows_without_image} rows without an image",
    },
}

# ----------------------------------------------------------------- hashing
_N = 32
_D = np.array([[np.cos(np.pi * (2 * x + 1) * u / (2 * _N)) for x in range(_N)] for u in range(_N)])


def _phash(a):
    c = _D @ a @ _D.T
    low = c[:8, :8].flatten()
    bits = low > np.median(low[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def analyze(path):
    r = {"path": path, "error": "", "bytes": 0}
    try:
        r["bytes"] = os.path.getsize(path)
        if r["bytes"] == 0:
            r["error"] = "empty file"
            return r
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        r["sha256"] = h.hexdigest()
        with Image.open(path) as im:
            r["format"] = im.format or "?"
            r["width"], r["height"] = im.size
            r["mode"] = im.mode
            if im.format == "JPEG":
                im.draft("RGB", (512, 512))
            im.load()
            g = ImageOps.exif_transpose(im).convert("L")
        small = g.copy()
        small.thumbnail((256, 256))
        s = np.asarray(small, dtype=np.float32)
        r["luma"] = float(s.mean())
        lap = (s[1:-1, :-2] + s[1:-1, 2:] + s[:-2, 1:-1] + s[2:, 1:-1] - 4 * s[1:-1, 1:-1])
        r["sharp"] = float(lap.var()) if lap.size else 0.0
        a = np.asarray(g.resize((_N, _N), Image.BILINEAR), dtype=np.float64)
        variants = []
        for k in range(4):
            rot = np.rot90(a, k)
            variants.append(_phash(rot))
            variants.append(_phash(np.fliplr(rot)))
        r["phash"] = variants  # [0] is the image as-is
        r["thumb"] = np.asarray(g.resize((32, 32), Image.BILINEAR), dtype=np.uint8).tobytes()
    except Exception as e:  # unreadable, truncated, not an image...
        r["error"] = f"{type(e).__name__}: {e}".replace(path, os.path.basename(path))[:200]
    return r


# ----------------------------------------------------------------- discovery
def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def discover(root, extra_skip):
    files, skipped = [], []
    skip = SKIP_DIRS | {norm(x) for x in extra_skip}
    for dp, dns, fns in os.walk(root):
        keep = []
        for d in dns:
            if d.lower() in skip or norm(d) in skip:
                skipped.append(os.path.relpath(os.path.join(dp, d), root))
            elif os.path.isfile(os.path.join(dp, d, "package.json")) or \
                    os.path.isdir(os.path.join(dp, d, ".git")):
                skipped.append(os.path.relpath(os.path.join(dp, d), root) + "  (code project)")
            else:
                keep.append(d)
        dns[:] = sorted(keep)
        for fn in sorted(fns):
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                files.append(os.path.join(dp, fn))
    return files, skipped


def label_of(path, root):
    parts = list(os.path.relpath(path, root).split(os.sep)[:-1])
    split = None
    rest = []
    for p in parts:
        n = norm(p)
        if split is None and n in SPLIT_NAMES:
            split = SPLIT_NAMES[n]
        else:
            rest.append(p.strip())
    return split, rest


def strip_common_prefix(lists):
    if len(set(map(tuple, lists))) < 2:
        return ["/".join(x) or "(root)" for x in lists]
    i = 0
    while all(len(x) > i + 1 for x in lists) and len({x[i] for x in lists}) == 1:
        i += 1
    return ["/".join(x[i:]) or "(root)" for x in lists]


FILE_COLS = ["file", "filename", "file_name", "filepath", "file_path", "path", "image",
             "image_id", "image_name", "img", "imagen", "archivo", "id", "name", "fname"]
LABEL_COLS = ["label", "labels", "class", "class_name", "category", "target", "diagnosis",
              "species", "clase", "etiqueta", "categoria", "categoría"]
SPLIT_COLS = ["split", "set", "subset", "partition", "fold", "particion", "partición"]


def _key(s):
    return s.strip().replace("\\", "/").lstrip("./").lower()


def load_labels(csv_path):
    """Read a labels CSV -> (by_relpath, by_name, by_stem, n_rows). Columns are guessed."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;	|")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(f, dialect))
    if not rows:
        sys.exit(f"Empty labels file: {csv_path}")
    head = [h.strip().lower() for h in rows[0]]

    def pick(cands, default):
        for c in cands:
            if c in head:
                return head.index(c)
        return default
    fi, li = pick(FILE_COLS, 0), pick(LABEL_COLS, 1 if len(head) > 1 else 0)
    si = pick(SPLIT_COLS, None)
    by_rel, by_name, by_stem = {}, {}, {}
    for row in rows[1:]:
        if len(row) <= max(fi, li):
            continue
        f_ = _key(row[fi])
        lab = row[li].strip()
        sp = SPLIT_NAMES.get(norm(row[si])) if si is not None and si < len(row) else None
        by_rel[f_] = (lab, sp)
        by_name.setdefault(f_.split("/")[-1], (lab, sp))
        by_stem.setdefault(os.path.splitext(f_.split("/")[-1])[0], (lab, sp))
    return by_rel, by_name, by_stem, len(rows) - 1


# ----------------------------------------------------------------- similarity
class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def _ham(a, B):
    """a: (c,) uint64, B: (n,) uint64 -> (c, n) hamming distances."""
    x = np.bitwise_xor(a[:, None], B[None, :])
    return POP[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1, dtype=np.uint8)


def _orientations(t):
    """The 8 rotations/mirrors of a flattened 32x32 thumbnail."""
    a = t.reshape(32, 32)
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        out += [r.flatten(), np.fliplr(r).flatten()]
    return out


def _same_picture(ta, tb, transforms):
    """Second, independent check: pixel correlation of 32x32 thumbnails in the best
    orientation. Hash collisions between different images (common with plain
    backgrounds: x-rays, products on white, leaves...) fail this test."""
    cands = _orientations(tb) if transforms else [tb]
    a = ta - ta.mean()
    na = np.linalg.norm(a)
    best = 0.0
    for b in cands:
        b = b - b.mean()
        nb = np.linalg.norm(b)
        if na < 1e-3 or nb < 1e-3:  # flat images: compare brightness instead
            c = 1.0 if na < 1e-3 and nb < 1e-3 and abs(ta.mean() - tb.mean()) < 8 else 0.0
        else:
            c = float(a @ b / (na * nb))
        best = max(best, c)
    return best


def near_pairs(base, variants, thumbs, thr, transforms=True, floor=0.85):
    """Pairs (i, j, dist, corr) with i<j: perceptual-hash distance <= thr and thumbnail
    correlation >= floor. The caller splits them into sure / possible by corr."""
    n = len(base)
    out = []
    step = max(1, 4_000_000 // max(n, 1))
    for s in range(0, n, step):
        idx = np.arange(s, min(n, s + step))
        if transforms:
            d = np.full((len(idx), n), 255, dtype=np.uint8)
            for k in range(variants.shape[1]):
                np.minimum(d, _ham(variants[idx, k], base), out=d)
        else:
            d = _ham(base[idx], base)
        ii, jj = np.nonzero(d <= thr)
        for a, b in zip(ii, jj):
            i, j = int(idx[a]), int(b)
            if j > i:
                c = _same_picture(thumbs[i], thumbs[j], transforms)
                if c >= floor:
                    out.append((i, j, int(d[a, b]), c))
    return out


def similar_names(classes):
    def toks(c):
        last = c.split("/")[-1]
        t = [w for w in re.split(r"[\s_\-.]+", last.lower()) if w and w not in NOISE_TOKENS]
        return t
    out = []
    cl = sorted(classes)
    for i in range(len(cl)):
        for j in range(i + 1, len(cl)):
            a, b = toks(cl[i]), toks(cl[j])
            if not a or not b:
                continue
            sa, sb = set(a), set(b)
            ratio = difflib.SequenceMatcher(None, " ".join(a), " ".join(b)).ratio()
            if sa == sb or sa <= sb or sb <= sa or ratio >= 0.85:
                out.append((cl[i], cl[j]))
    return out


# ----------------------------------------------------------------- split maker
def make_split(recs, group_of, ratios, seed=13):
    rng = np.random.default_rng(seed)
    by_class = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(recs):
        by_class[r["class"]][group_of[i]].append(i)
    names = ["train", "val", "test"]
    assign = {}
    for c, groups in by_class.items():
        gl = list(groups.values())
        rng.shuffle(gl)
        gl.sort(key=len, reverse=True)  # place big groups first, then fill greedily
        total = sum(len(g) for g in gl)
        target = [ratios[k] * total for k in range(3)]
        have = [0, 0, 0]
        for g in gl:
            k = int(np.argmax([target[x] - have[x] for x in range(3)]))
            for i in g:
                assign[i] = names[k]
            have[k] += len(g)
    return assign


# ----------------------------------------------------------------- report
def thumb_b64(path, size=110):
    try:
        with Image.open(path) as im:
            im.draft("RGB", (size * 2, size * 2))
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=70)
            return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def pl(n, word):
    return f"{n} {word[0] if n == 1 else word[1]}"


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def main():
    ap = argparse.ArgumentParser(description="Audit an image dataset (read-only).")
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lang", default="es", choices=["es", "en"])
    ap.add_argument("--threshold", type=int, default=6,
                    help="max perceptual-hash distance for near duplicates (0-64, default 6)")
    ap.add_argument("--exclude", nargs="*", default=[], help="extra folder names to skip")
    ap.add_argument("--no-transforms", action="store_true",
                    help="do not look for rotated/mirrored copies")
    ap.add_argument("--make-split", default=None, help="e.g. 70,15,15 -> writes splits.csv")
    ap.add_argument("--min-class", type=int, default=50)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-gallery", type=int, default=30)
    ap.add_argument("--min-corr", type=float, default=0.96,
                    help="thumbnail correlation needed to count a near duplicate as sure; "
                         "weaker matches (>= 0.85) are listed as 'possible' for review")
    ap.add_argument("--labels", default=None,
                    help="CSV with one row per image (file + label [+ split]) for datasets "
                         "that are not organized in class folders")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    L = T[args.lang]
    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        sys.exit(f"Not a folder: {root}")
    out = os.path.abspath(args.out or os.path.join(os.getcwd(),
                          "dataset-doctor-" + re.sub(r"[^\w\-]+", "_", os.path.basename(root))))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    files, skipped = discover(root, args.exclude)
    print(f"[1/4] {len(files)} image files found ({len(skipped)} folders skipped)", flush=True)
    if not files:
        sys.exit("No images found.")

    recs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for n, r in enumerate(ex.map(analyze, files, chunksize=16), 1):
            recs.append(r)
            if n % 500 == 0:
                print(f"      {n}/{len(files)}", flush=True)
    print("[2/4] images analyzed", flush=True)

    raw_labels = []
    for r in recs:
        r["rel"] = os.path.relpath(r["path"], root).replace(os.sep, "/")
        r["split"], rest = label_of(r["path"], root)
        raw_labels.append(rest)
    for r, c in zip(recs, strip_common_prefix(raw_labels)):
        r["class"] = c
    csv_info = None
    if args.labels:
        lp = args.labels if os.path.isfile(args.labels) else os.path.join(root, args.labels)
        by_rel, by_name, by_stem, n_rows = load_labels(lp)
        matched, unlabeled = set(), 0
        for r in recs:
            k = _key(r["rel"])
            name = k.split("/")[-1]
            hit = None
            for cand in (k, "/".join(k.split("/")[1:])):
                if cand in by_rel:
                    hit, key = by_rel[cand], ("rel", cand)
                    break
            if hit is None and name in by_name:
                hit, key = by_name[name], ("name", name)
            if hit is None and os.path.splitext(name)[0] in by_stem:
                hit, key = by_stem[os.path.splitext(name)[0]], ("stem", os.path.splitext(name)[0])
            if hit is None:
                r["class"] = "(unlabeled)"
                unlabeled += 1
            else:
                r["class"] = hit[0] or "(empty label)"
                r["split"] = hit[1] or r["split"]
                matched.add(key)
        csv_info = {"file": os.path.abspath(lp), "rows": n_rows,
                    "images_without_label": unlabeled,
                    "rows_without_image": max(0, n_rows - len(matched))}

    bad = [r for r in recs if r["error"]]
    good_idx = [i for i, r in enumerate(recs) if not r["error"]]
    G = [recs[i] for i in good_idx]
    splits_present = sorted({r["split"] for r in recs if r["split"]})

    # extension mismatch
    ext_bad = [r for r in G if r["format"] in FORMAT_EXT and
               os.path.splitext(r["path"])[1].lower() not in FORMAT_EXT[r["format"]]]

    # duplicates
    uf = UF(len(G))
    by_sha = defaultdict(list)
    for i, r in enumerate(G):
        by_sha[r["sha256"]].append(i)
    exact_groups = [v for v in by_sha.values() if len(v) > 1]
    for g in exact_groups:
        for i in g[1:]:
            uf.union(g[0], i)
    print("[3/4] comparing images for near duplicates...", flush=True)
    base = np.array([r["phash"][0] for r in G], dtype=np.uint64)
    variants = np.array([r["phash"] for r in G], dtype=np.uint64)
    thumbs = np.frombuffer(b"".join(r["thumb"] for r in G), dtype=np.uint8)         .reshape(len(G), 1024).astype(np.float32)
    transforms = not args.no_transforms and len(G) <= 40000
    allp = [p for p in near_pairs(base, variants, thumbs, args.threshold, transforms)
            if G[p[0]]["sha256"] != G[p[1]]["sha256"]]
    for i, j, _, c in allp:
        if c >= args.min_corr:
            uf.union(i, j)
    # Weaker matches are not counted as duplicates: they go to a "check by eye" list.
    possible = sorted([p for p in allp if p[3] < args.min_corr and uf.find(p[0]) != uf.find(p[1])],
                      key=lambda p: -p[3])
    comp = defaultdict(list)
    for i in range(len(G)):
        comp[uf.find(i)].append(i)
    groups = [g for g in comp.values() if len(g) > 1]
    group_of = {i: uf.find(i) for i in range(len(G))}

    leak, conflict, redundant = [], [], []
    for g in groups:
        classes = {G[i]["class"] for i in g}
        sp = {G[i]["split"] for i in g}
        kind = "exact" if len({G[i]["sha256"] for i in g}) == 1 else "near"
        item = {"kind": kind, "members": g}
        if len(sp - {None}) > 1:
            leak.append(item)
        if len(classes) > 1:
            conflict.append(item)
        if len(classes) == 1 and len(sp) == 1:
            redundant.append(item)
    near_only = [g for g in groups if len({G[i]["sha256"] for i in g}) > 1]

    # balance
    cls_count = Counter(r["class"] for r in G)
    split_cls = defaultdict(Counter)
    for r in G:
        split_cls[r["split"] or "-"][r["class"]] += 1
    ratio = max(cls_count.values()) / max(1, min(cls_count.values()))
    few = [c for c, n in cls_count.items() if n < args.min_class]

    # names
    name_pairs = similar_names(list(cls_count))

    # shortcuts
    shortcuts = []
    for feat, key in (("size", lambda r: f'{r["width"]}x{r["height"]}'),
                      ("format", lambda r: r["format"]), ("mode", lambda r: r["mode"])):
        allv = Counter(key(r) for r in G)
        if len(allv) < 2:
            continue
        for c, n in cls_count.items():
            if n < 10 or len(cls_count) < 2:
                continue
            cv = Counter(key(r) for r in G if r["class"] == c)
            val, k = cv.most_common(1)[0]
            share = k / n
            other_total = len(G) - n
            other = (allv[val] - k) / max(1, other_total)
            if share >= 0.8 and other <= 0.1:
                shortcuts.append({"class": c, "feature": feat, "value": val,
                                  "share": share, "other": other})
    lumas = np.array([r["luma"] for r in G])
    for c, n in cls_count.items():
        if n < 10 or len(cls_count) < 2:
            continue
        m = np.array([r["class"] == c for r in G])
        cm, om = float(np.median(lumas[m])), float(np.median(lumas[~m]))
        if abs(cm - om) > 40:
            shortcuts.append({"class": c, "feature": "luma", "value": round(cm),
                              "share": cm, "other": om})

    # quality
    small = [r for r in G if min(r["width"], r["height"]) < 64]
    sharp = np.array([r["sharp"] for r in G])
    blur_cut = min(15.0, float(np.percentile(sharp, 2))) if len(G) > 20 else 15.0
    blurry = [r for r in G if r["sharp"] < max(blur_cut, 5.0)]
    dark = [r for r in G if r["luma"] < 25]
    bright = [r for r in G if r["luma"] > 235]

    # split suggestion
    split_assign = None
    if args.make_split:
        rr = [float(x) for x in args.make_split.split(",")]
        rr = [x / sum(rr) for x in rr] + [0.0] * (3 - len(rr))
        split_assign = make_split(G, group_of, rr[:3])

    # health score (indicative)
    n = len(recs)
    dup_files = sum(len(g) - 1 for g in groups)
    leak_files = sum(len(x["members"]) for x in leak)
    conf_files = sum(len(x["members"]) for x in conflict)
    score = 100.0
    score -= min(15, 100 * len(bad) / n)
    score -= min(20, 150 * dup_files / n)
    score -= min(25, 300 * leak_files / n)
    score -= min(15, 150 * conf_files / n)
    score -= min(15, max(0.0, ratio - 1.5) * 2.5)
    score -= min(10, 4 * len(shortcuts))
    score -= min(5, 2 * len(name_pairs))
    score = max(0, round(score))
    print("[4/4] writing report", flush=True)

    # ---------------- outputs
    def sev(cond_crit, cond_warn):
        return L["sev_crit"] if cond_crit else (L["sev_warn"] if cond_warn else L["ok"])

    summary = []
    if csv_info:
        summary.append((L["csv"], L["csv_fmt"].format(**csv_info),
                        sev(False, csv_info["images_without_label"] or
                            csv_info["rows_without_image"])))
    summary += [
        (L["corrupt"], len(bad), sev(False, bad)),
        (L["ext"], len(ext_bad), sev(False, ext_bad)),
        (L["exact"], pl(len(exact_groups), L["groups"]) + " / " +
         pl(sum(len(g) for g in exact_groups), L["files"]),
         sev(False, exact_groups)),
        (L["near"], pl(len(near_only), L["groups"]) + " / " +
         pl(sum(len(g) for g in near_only), L["files"]), sev(False, near_only)),
        (L["possible"], pl(len(possible), L["pairs"]), L["sev_info"] if possible else L["ok"]),
        (L["leak"], pl(len(leak), L["groups"]) if splits_present else L["none"],
         sev(leak, False) if splits_present else L["sev_info"]),
        (L["conflict"], pl(len(conflict), L["groups"]), sev(conflict, False)),
        (L["balance"], f'{L["ratio"]} {ratio:.1f}x', sev(ratio >= 10, ratio >= 3 or few)),
        (L["names"], len(name_pairs), sev(False, name_pairs)),
        (L["shortcut"], len(shortcuts), sev(False, shortcuts)),
        (L["quality"], len(small) + len(blurry) + len(dark) + len(bright),
         sev(False, small or dark or bright or len(blurry) > 0)),
    ]

    def gl(g):
        return [{"file": G[i]["rel"], "class": G[i]["class"], "split": G[i]["split"]}
                for i in g]

    findings = {
        "root": root, "language": args.lang, "images": n, "readable": len(G),
        "health_score": score, "seconds": round(time.time() - t0, 1),
        "classes": dict(cls_count.most_common()), "splits_present": splits_present,
        "per_split": {k: dict(v) for k, v in split_cls.items()},
        "skipped_folders": skipped, "labels_csv": csv_info,
        "corrupt": [{"file": r["rel"], "error": r["error"]} for r in bad],
        "extension_mismatch": [{"file": r["rel"], "format": r["format"]} for r in ext_bad],
        "exact_duplicate_groups": [gl(g) for g in exact_groups],
        "near_duplicate_groups": [gl(g) for g in near_only],
        "possible_near_duplicate_pairs": [
            {"a": gl([i])[0], "b": gl([j])[0], "similarity": round(c, 3)}
            for i, j, _, c in possible[:500]],
        "leakage_groups": [dict(kind=x["kind"], files=gl(x["members"])) for x in leak],
        "label_conflict_groups": [dict(kind=x["kind"], files=gl(x["members"]))
                                  for x in conflict],
        "imbalance_ratio": round(ratio, 2), "small_classes": few,
        "similar_class_names": name_pairs, "shortcuts": shortcuts,
        "quality": {"tiny": [r["rel"] for r in small], "blurry": [r["rel"] for r in blurry],
                    "dark": [r["rel"] for r in dark], "bright": [r["rel"] for r in bright]},
        "summary": [{"check": a, "result": str(b), "severity": c} for a, b, c in summary],
    }
    with open(os.path.join(out, "findings.json"), "w", encoding="utf-8") as f:
        json.dump(findings, f, ensure_ascii=False, indent=1)

    with open(os.path.join(out, "images.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "class", "split", "format", "width", "height", "mode", "bytes",
                    "brightness", "sharpness", "dup_group", "error"])
        gi = {good_idx[i]: i for i in range(len(G))}
        for k, r in enumerate(recs):
            g = ""
            if k in gi and len(comp[group_of[gi[k]]]) > 1:
                g = group_of[gi[k]]
            w.writerow([r["rel"], r.get("class"), r.get("split") or "", r.get("format", ""),
                        r.get("width", ""), r.get("height", ""), r.get("mode", ""), r["bytes"],
                        round(r.get("luma", 0), 1), round(r.get("sharp", 0), 1), g, r["error"]])

    with open(os.path.join(out, "duplicates.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "kind", "file", "class", "split", "cross_class", "cross_split"])
        for gid, g in enumerate(sorted(groups, key=len, reverse=True), 1):
            kind = "exact" if len({G[i]["sha256"] for i in g}) == 1 else "near"
            cc = len({G[i]["class"] for i in g}) > 1
            cs = len({G[i]["split"] for i in g} - {None}) > 1
            for i in g:
                w.writerow([gid, kind, G[i]["rel"], G[i]["class"], G[i]["split"] or "", cc, cs])

    if split_assign is not None:
        with open(os.path.join(out, "splits.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["file", "class", "split", "dup_group"])
            for i, r in enumerate(G):
                w.writerow([r["rel"], r["class"], split_assign[i], group_of[i]])

    # markdown
    md = [f'# {L["title"]}', "",
          f'- **{L["root"]}:** `{os.path.basename(root)}`',
          f'- **{L["images"]}:** {n} ({len(G)} OK)',
          f'- **{L["classes"]}:** {len(cls_count)}',
          f'- **{L["splits"]}:** {", ".join(splits_present) or L["none"]}',
          f'- **{L["score"]}:** {score}/100',
          f'- **{L["time"]}:** {findings["seconds"]} s', "",
          f'## {L["summary"]}', "", "| | | |", "|---|---|---|"]
    md += [f"| {a} | {b} | {c} |" for a, b, c in summary]
    md += ["", f'## {L["balance"]}', "", f'| {L["class"]} | ' +
           " | ".join(sorted(split_cls)) + " | Total |",
           "|---|" + "---|" * (len(split_cls) + 1)]
    for c, k in cls_count.most_common():
        md.append(f"| {c} | " + " | ".join(str(split_cls[s][c]) for s in sorted(split_cls))
                  + f" | {k} |")
    if few:
        md += ["", f'{L["few"]} (< {args.min_class}): ' + ", ".join(few)]
    if not splits_present:
        md += ["", f'> {L["nosplit"]}']
    if name_pairs:
        md += ["", f'## {L["names"]}', ""] + [f"- `{a}`  ↔  `{b}`" for a, b in name_pairs]
    if shortcuts:
        md += ["", f'## {L["shortcut"]}', ""]
        for s in shortcuts:
            if s["feature"] == "luma":
                md.append(f'- **{s["class"]}**: ' + L["luma"].format(c=s["share"], o=s["other"]))
            else:
                md.append(f'- **{s["class"]}** ' + L["dominant"].format(
                    share=s["share"], feat=s["feature"], val=s["value"], other=s["other"]))
    for title, items in ((L["leak"], leak), (L["conflict"], conflict)):
        if items:
            md += ["", f"## {title}", ""]
            for x in items[:15]:
                md.append(f'- ({L["kind_" + x["kind"]]}) ' + " · ".join(
                    f'`{G[i]["rel"]}` [{G[i]["class"]}{"/" + G[i]["split"] if G[i]["split"] else ""}]'
                    for i in x["members"][:4]))
            if len(items) > 15:
                md.append(f'- … +{len(items) - 15}')
    if bad:
        md += ["", f'## {L["corrupt"]}', ""] + [f'- `{r["rel"]}`: {r["error"]}' for r in bad[:30]]
    if ext_bad:
        md += ["", f'## {L["ext"]}', ""] + [f'- `{r["rel"]}` → {r["format"]}' for r in ext_bad[:30]]
    if possible:
        md += ["", f'## {L["possible"]}', ""] + [
            f'- `{G[i]["rel"]}` ↔ `{G[j]["rel"]}` ({c:.2f})' for i, j, _, c in possible[:20]]
        if len(possible) > 20:
            md.append(f"- … +{len(possible) - 20}")
    md += ["", f'## {L["quality"]}', "",
           f'- {L["small"]}: {len(small)}', f'- {L["blurry"]}: {len(blurry)}',
           f'- {L["dark"]}: {len(dark)}', f'- {L["bright"]}: {len(bright)}', "",
           f'**{L["sizes"]}:** ' + ", ".join(f"{k} ({v})" for k, v in Counter(
               f'{r["width"]}x{r["height"]}' for r in G).most_common(6)),
           "", f'**{L["modes"]}:** ' + ", ".join(f"{k} ({v})" for k, v in Counter(
               r["mode"] for r in G).most_common())]
    if skipped:
        md += ["", f'## {L["skipped"]}', ""] + [f"- `{s}`" for s in skipped[:20]]
    md += ["", f'_{L["files_listed"]}_']
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    # html with thumbnails
    prio = ([("leak", x["members"]) for x in leak] +
            [("conflict", x["members"]) for x in conflict if x not in leak] +
            [("near", g) for g in near_only if not any(g == x["members"] for x in leak + conflict)] +
            [("exact", g) for g in exact_groups] +
            [("possible", [i, j]) for i, j, _, _ in possible[:10]])
    seen, gallery = set(), []
    for tag, g in prio:
        key = tuple(sorted(g))
        if key in seen:
            continue
        seen.add(key)
        gallery.append((tag, g))
        if len(gallery) >= args.max_gallery:
            break
    color = {L["sev_crit"]: "#c0392b", L["sev_warn"]: "#d68910", L["ok"]: "#1e8449",
             L["sev_info"]: "#5d6d7e"}
    sc = "#1e8449" if score >= 80 else ("#d68910" if score >= 55 else "#c0392b")
    h = [f"""<!DOCTYPE html><html lang="{args.lang}"><head><meta charset="utf-8">
<title>{esc(L['title'])}</title><style>
body{{font-family:system-ui,Segoe UI,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}}
h1{{margin-bottom:4px}} .score{{font-size:44px;font-weight:700;color:{sc}}}
table{{border-collapse:collapse;width:100%;margin:12px 0}} td,th{{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left}}
.tag{{color:#fff;border-radius:4px;padding:2px 8px;font-size:12px;font-weight:600}}
.grp{{border:1px solid #ddd;border-radius:8px;padding:8px;margin:10px 0}}
.grp figure{{display:inline-block;margin:4px;width:120px;vertical-align:top;font-size:11px;word-break:break-all}}
.bar{{background:#5b8def;height:14px;border-radius:3px}} code{{background:#f3f3f3;padding:1px 4px}}
</style></head><body><h1>{esc(L['title'])}</h1><div><code>{esc(os.path.basename(root))}</code></div>
<p><span class="score">{score}</span>/100 · {esc(L['score'])} · {n} {esc(L['images'].lower())} · {len(cls_count)} {esc(L['classes'].lower())} · {esc(', '.join(splits_present) or L['none'])}</p>
<h2>{esc(L['summary'])}</h2><table>"""]
    for a, b, c in summary:
        h.append(f'<tr><td>{esc(a)}</td><td>{esc(b)}</td><td><span class="tag" '
                 f'style="background:{color.get(c, "#888")}">{esc(c)}</span></td></tr>')
    h.append(f'</table><h2>{esc(L["balance"])}</h2><table>')
    mx = max(cls_count.values())
    for c, k in cls_count.most_common():
        h.append(f'<tr><td style="width:35%">{esc(c)}</td><td style="width:8%">{k}</td>'
                 f'<td><div class="bar" style="width:{100 * k / mx:.1f}%"></div></td></tr>')
    h.append("</table>")
    if not splits_present:
        h.append(f'<p>⚠ {esc(L["nosplit"])}</p>')
    if name_pairs:
        h.append(f'<h2>{esc(L["names"])}</h2><ul>' + "".join(
            f"<li><code>{esc(a)}</code> ↔ <code>{esc(b)}</code></li>" for a, b in name_pairs)
            + "</ul>")
    if shortcuts:
        h.append(f'<h2>{esc(L["shortcut"])}</h2><ul>')
        for s in shortcuts:
            txt = (L["luma"].format(c=s["share"], o=s["other"]) if s["feature"] == "luma" else
                   L["dominant"].format(share=s["share"], feat=s["feature"], val=s["value"],
                                        other=s["other"]))
            h.append(f'<li><b>{esc(s["class"])}</b> {esc(txt)}</li>')
        h.append("</ul>")
    if gallery:
        names = {"leak": L["leak"], "conflict": L["conflict"], "near": L["near"],
                 "exact": L["exact"], "possible": L["possible"]}
        h.append(f'<h2>{esc(L["gallery"])}</h2>')
        for tag, g in gallery:
            h.append(f'<div class="grp"><b>{esc(names[tag])}</b><br>')
            for i in g[:6]:
                r = G[i]
                b64 = thumb_b64(r["path"])
                h.append(f'<figure><img src="data:image/jpeg;base64,{b64}" width="110">'
                         f'<figcaption><b>{esc(r["class"])}</b>'
                         f'{" / " + esc(r["split"]) if r["split"] else ""}<br>'
                         f'{esc(os.path.basename(r["rel"]))}</figcaption></figure>')
            if len(g) > 6:
                h.append(f"<span>+{len(g) - 6}</span>")
            h.append("</div>")
    h.append(f'<p><i>{esc(L["files_listed"])}</i></p></body></html>')
    with open(os.path.join(out, "report.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(h))

    print(f"\nHealth score: {score}/100  |  {n} images  |  {len(cls_count)} classes  |  "
          f"{time.time() - t0:.1f}s")
    for a, b, c in summary:
        print(f"  [{c}] {a}: {b}")
    print(f"\nReport folder: {out}")


if __name__ == "__main__":
    main()
