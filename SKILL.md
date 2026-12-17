---
name: dataset-doctor
description: Audits any image dataset for machine learning before training (classification datasets in class folders, train/val/test folders, or a flat folder plus a labels CSV) and explains what is wrong with it - corrupt files, exact and near-duplicate images (including resized, recompressed, rotated or mirrored copies), train/val/test leakage, the same image under two labels, class imbalance, look-alike class names, "shortcut" traits (one class is all one resolution, format or brightness) and tiny, blurry or dark images - then proposes a leak-free split. Works for any domain (medical, animals, products, plants, satellite...). Use it whenever someone has a folder of images to train, fine-tune or evaluate a vision model on, asks if their dataset is good, clean or ready, suspects their accuracy is too good to be true, merged datasets from Kaggle, Roboflow or papers, or asks in Spanish ("revisa mi dataset", "limpiar imágenes", "duplicados", "fuga de datos", "desbalance de clases"), even if they never say "audit".
---

# dataset-doctor

A read-only checkup for image datasets, for any subject matter. The bundled script does the
heavy lifting (hashing, comparing, counting). Your job is to run it, check its doubtful cases
with your own eyes, and turn the results into a short diagnosis with concrete next steps.

## Why this matters

When a small vision project reports 99% accuracy, the cause is usually the data, not the model:

- The same photo is in train and test, often resized, recompressed or mirrored, so a filename
  check misses it.
- Two downloaded datasets were merged and one class ended up with two folder names.
- One class came from a different camera, source or year, and the network learns the
  resolution, format or brightness instead of the content.

These problems are invisible when browsing folders and cheap to find with hashes. Catching them
before training keeps a paper, thesis or product decision from resting on an inflated number.

## Workflow

### 1. Work out how the dataset is labeled

Look at the folder before running anything:

- **Class folders** (`root/<class>/img.jpg`), optionally under split folders
  (`root/train/<class>/...`; also `val`, `valid`, `test`, `entrenamiento`, `validacion`,
  `prueba`): the script infers class and split from the path. Nothing else is needed.
- **Flat folder plus a CSV** (Kaggle style: `images/` and `train.csv` or `labels.csv` with a
  filename column and a label column, sometimes a split column): pass `--labels <csv>`. The
  script guesses the columns (`file/filename/image/image_id/path/id` for the file,
  `label/class/category/target/diagnosis` for the label, `split/set/fold` for the split) and
  matches by relative path, then file name, then file name without extension. If the CSV's
  columns are unusual, write a small `file,label[,split]` CSV in a temporary folder from it
  and pass that instead.
- **Detection or segmentation datasets** (YOLO `labels/*.txt`, COCO JSON): the per-image checks
  (duplicates, leakage between `train/` and `val/`, corrupt files, quality, shortcuts by split
  folder) still apply, but "class" is just the folder. Tell the person that class balance and
  label conflicts are not meaningful in this mode.

If the person points at a larger project folder, the script already skips code folders (`.git`,
`node_modules`, virtual environments, any folder with `package.json`). Confirm the dataset root
with them if it is ambiguous, and use `--exclude` for other folders that are not data, such as
pre-augmented copies.

### 2. Run the audit

The audit needs only Pillow and numpy. Install them if they are missing.

```bash
python <skill-dir>/scripts/audit.py "<dataset-root>" --out "<report-dir>" --lang es
```

| Option | When to use it |
|---|---|
| `--lang es\|en` | Match the language the person writes in. |
| `--out DIR` | Always put the report **outside** the dataset (a sibling or temp folder), so the dataset stays untouched and report thumbnails are never mistaken for training data. |
| `--labels file.csv` | Flat folder plus CSV datasets, as described above. |
| `--make-split 70,15,15` | When there is no train/val/test split, or when leakage is found. It writes `splits.csv`, a split stratified by class that keeps every duplicate group on one side. |
| `--threshold N` | Default 6 (of 64 bits). Raise it to 8–10 to catch heavier edits. |
| `--min-corr X` | Default 0.96. The confirmation level for "sure" near duplicates. Lower it (to 0.93) when crops or color edits are expected to count. Raise it (to 0.98) for very uniform imagery where different specimens look alike. |

Speed is roughly 2–5k images per minute. Above 40k images the script turns off rotated and
mirrored matching automatically, to keep it fast.

### 3. Check the doubtful cases yourself

Read `findings.json` and `report.md` in the report folder. Two parts need your eyes before
you report them:

- **`possible_near_duplicate_pairs`**: pairs that matched on the hash but only moderately on
  the pixels. In datasets with plain backgrounds (x-rays, products on white, microscopy,
  documents) many of these are different images. Open a handful of the top pairs with your
  image-reading tool, ideally pasted side by side into one image with Pillow, and tell the
  person what they are: "8 of the 10 I checked are the same photo cropped", or "they are
  different specimens on the same background, ignore them". If the real ones dominate, rerun
  with a lower `--min-corr` so they are counted.
- **A sample of the sure near-duplicate groups**, above all those behind leakage or label
  conflicts. Confirm 2–3 of them so you can say "verified" rather than "the hash says".

### 4. Write the diagnosis

Use the format below, and tell the person where `report.html` is so they can see the
thumbnails themselves.

## How to interpret each finding

Order the diagnosis by impact on the final model, not by the order of the report:

1. **Leakage between splits** (critical): test accuracy is inflated by exactly these images.
   Fix it by rebuilding the split with `--make-split` or by moving each group to one side. If
   their training code splits randomly at load time (`validation_split=`, `random_split`,
   `train_test_split` on file lists), the folders cannot show it. Warn them and suggest
   `splits.csv`.
2. **Label conflicts** (critical): the same image is taught as two classes. A human has to
   decide the right label. Never pick one silently.
3. **Look-alike class names**: usually two source datasets naming the same class differently
   (`Dog`, `dogs`, `RESIZED_dog`). Ask whether they really are the same class before merging,
   because sometimes they differ (`healthy_fruit` vs `healthy_fruit_leaf`).
4. **Shortcuts**: one class is almost all of one resolution, format, color mode or brightness,
   and the others are not. The model can score well by learning that trait. Fix it by
   resizing everything to one size and re-encoding to one format before training, and mention
   it in the methodology.
5. **Imbalance**: above about 3x, use class weights or targeted augmentation. Above about 10x,
   report per-class recall and F1, not only accuracy.
6. **Duplicates within one class**: they inflate counts and waste training time. Keep one per
   group unless there is a reason not to.
7. **CSV problems** (images without a label, rows without an image): often a path prefix
   mismatch. Check a couple of rows before calling them missing.
8. **Corrupt files, wrong extensions, tiny, blurry or dark images**: list them. They are usually
   removed or re-exported.

The health score is a rough headline for the report, not a grade. Don't build the explanation
around it.

## Output format

Reply in the person's language. Keep it scannable:

```
## Diagnóstico: <dataset name> — <score>/100
<1–2 sentences: overall state and the single most important problem>

### Problemas (por impacto)
1. **<problem>** — <numbers>. <why it matters, in one sentence>. → <concrete fix>
2. ...

### Revisado a ojo
- <what you confirmed or ruled out among the sure and possible duplicates>

### Lo que está bien
- <checks that passed, briefly>

### Siguientes pasos
- <ordered and actionable; offer to do the safe ones>

Informe completo: <path to report.html> (miniaturas), duplicates.csv, images.csv
```

## Ground rules

- **Read-only by default.** The script never changes the dataset, and you shouldn't either
  unless the person explicitly asks. Datasets are often the only copy of months of work.
- For cleanup, prefer moving files to a `_quarantine/` folder outside the class folders over
  deleting them. List exactly what will move, and get a yes first.
- Don't merge or rename class folders on your own. Propose it and wait for an answer.
