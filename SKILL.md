---
name: dataset-doctor
description: Audits an image dataset for machine-learning (classification) before training and explains what is wrong with it - corrupt files, exact and near-duplicate images (including rotated/mirrored copies), train/val/test leakage, the same image under two labels, class imbalance, look-alike class folder names, "shortcut" traits (one class is all one resolution/format/brightness), and tiny/blurry/dark images - then proposes a leak-free split. Use it whenever someone has a folder of images organized by class and wants to train, fine-tune or evaluate a model on it, asks whether their dataset is "good", "clean" or "ready", suspects their accuracy is too good to be true, merged datasets downloaded from Kaggle/Roboflow/papers, or asks in Spanish ("revisa mi dataset", "limpiar imágenes", "duplicados", "fuga de datos", "desbalance de clases"), even if they never say "audit".
---

# dataset-doctor

A read-only checkup for image-classification datasets. The bundled script does the
heavy lifting (hashing, comparing, counting); your job is to run it, read the results
critically, and turn them into a short diagnosis with concrete next steps the person
can act on.

## Why this matters

Most "my model gets 99%" stories in small image projects come from the data, not the
model: the same photo sits in train and test (often resized or mirrored, so a filename
check misses it), two downloaded datasets were merged so one disease has two folder
names, or one class came from a different camera and the network learns the resolution
instead of the disease. These problems are invisible when browsing folders and cheap to
find with hashes. Catching them before training saves a thesis chapter from being
built on an inflated number.

## Workflow

1. **Find the dataset root.** The folder whose subfolders are classes (optionally inside
   `train/ val/ test/`). If the person points at a larger project folder, the script
   already skips code folders (`.git`, `node_modules`, venvs, any folder with
   `package.json`), but confirm the root with them if it is ambiguous. Use `--exclude`
   for other folders that are not data (e.g. augmented copies they don't want counted).

2. **Run the audit** (needs only Pillow and numpy; install them if missing):

   ```bash
   python <skill-dir>/scripts/audit.py "<dataset-root>" --out "<report-dir>" --lang es
   ```

   - `--lang es|en`: match the language the person writes in.
   - `--out`: put the report **outside** the dataset folder (e.g. a sibling folder or a
     temp folder) so the dataset stays untouched and the report's thumbnails are never
     mistaken for training images.
   - `--make-split 70,15,15`: add this when the dataset has no train/val/test folders,
     or when the audit finds leakage. It writes `splits.csv`, a stratified split that
     keeps every duplicate group on one side.
   - `--threshold N` (default 6, out of 64 bits): raise to 8–10 to catch more aggressive
     re-edits, lower to 3–4 if a dataset of very uniform images (e.g. leaves on a white
     background) produces near-duplicate groups that are really different specimens.
   - Large datasets: ~2–5k images/minute depending on the machine. Above 40k images,
     rotated/mirrored matching is turned off automatically to keep it fast.

3. **Read `findings.json` and `report.md`** in the report folder. Before presenting,
   sanity-check the near-duplicate groups: open 2–3 of the thumbnails in `report.html`
   or the image files (with your image-reading tool) and confirm they really are the
   same photo. Perceptual hashes are good but not perfect on very uniform images; say
   so if you see false positives and suggest a lower `--threshold`.

4. **Write the diagnosis** for the person (see format below) and tell them where
   `report.html` is so they can see the thumbnails themselves.

## How to interpret each finding

Order the diagnosis by impact on the final model, not by the order in the report:

1. **Leakage between splits** (critical): test accuracy is inflated by exactly these
   images. Fix: rebuild the split with `--make-split` or move the group to one side.
2. **Label conflicts** (critical): the same image taught as two classes. Someone has to
   decide the right label; never pick one silently.
3. **Look-alike class names**: usually two source datasets naming the same disease
   differently (`Black_ Sigatoka` vs `RESIZED BLACK SIGATOKA` vs `sigatoka`). Ask whether
   they are the same class before merging: sometimes they really differ (e.g.
   "Healthy Banana" fruit vs "Healthy Banana leaf").
4. **Shortcuts**: a class that is almost entirely one resolution, format, color mode or
   brightness while others are not. The model can score well by learning that trait.
   Fix: resize everything to one size and re-encode to one format before training, and
   mention it in the methodology.
5. **Imbalance**: ratio above ~3x deserves class weights or targeted augmentation;
   above ~10x, report per-class metrics (recall/F1), not just accuracy.
6. **Duplicates within one class**: inflate counts and waste training time; keep one
   per group unless the person has a reason.
7. **Corrupt / wrong extension / tiny / blurry / dark**: list them; usually remove or
   re-export.

The health score is a rough summary for the report's headline, not a grade. Don't
build the explanation around it.

## Output format

Reply in the person's language. Keep it scannable:

```
## Diagnóstico: <dataset name> — <score>/100
<1–2 sentences: overall state and the single most important problem>

### Problemas (por impacto)
1. **<problem>** — <numbers>. <why it matters in one sentence>. → <concrete fix>
2. ...

### Lo que está bien
- <checks that passed, briefly>

### Siguientes pasos
- <ordered, actionable; offer to do the safe ones>

Informe completo: <path to report.html> (miniaturas), duplicates.csv, images.csv
```

## Ground rules

- **Read-only by default.** The script never changes the dataset, and you shouldn't
  either unless the person explicitly asks. When they ask for cleanup, prefer moving
  files to a `_cuarentena/` (quarantine) folder outside the class folders over deleting,
  list exactly what will move, and get a yes first. Datasets are often the only copy
  of months of field photos.
- Don't merge or rename class folders on your own; propose it and wait.
- If the person's training code splits randomly at load time (e.g.
  `image_dataset_from_directory(validation_split=...)` or `random_split`), point out that
  the leakage check on folders can't see that split, and suggest using `splits.csv`.
