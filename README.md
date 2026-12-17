<div align="center">

# 🩺 dataset-doctor

**Tu modelo da 99% de precisión. ¿Seguro que no es tu dataset?**

Una skill para Claude que revisa tu dataset de imágenes **antes de entrenar** y encuentra
fugas entre train/test, duplicados, etiquetas cruzadas y atajos que inflan tus métricas.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Claude Skill](https://img.shields.io/badge/Claude-Skill-d97757)
![Read-only](https://img.shields.io/badge/no%20modifica%20tus%20datos-✓-success)

[Instalación](#-instalación) · [Uso](#-uso) · [Qué revisa](#-qué-revisa) · [English](#-english)

<img src="docs/report-demo.png" alt="Informe de dataset-doctor" width="720">

</div>

---

## 🤔 ¿Por qué?

En proyectos con datasets pequeños (tesis, Kaggle, papers), el "99%" casi nunca viene del modelo. Viene de los datos:

- La **misma foto** está en `train` y en `test`, pero **redimensionada o girada**, así que comparar nombres de archivo no la detecta.
- Uniste dos datasets descargados y la misma enfermedad quedó con **dos nombres de carpeta**.
- Todas las fotos de una clase vienen de **otra cámara**, y la red aprende la resolución en lugar de la enfermedad.

`dataset-doctor` encuentra todo eso en segundos, **sin GPU, sin internet y sin tocar tus archivos**.

## 📦 Instalación

### Opción 1: Claude Code (recomendada)

Clona el repositorio dentro de tu carpeta de skills:

**Windows (PowerShell)**
```powershell
git clone https://github.com/MundoCode777/dataset-doctor "$env:USERPROFILE\.claude\skills\dataset-doctor"
pip install -r "$env:USERPROFILE\.claude\skills\dataset-doctor\requirements.txt"
```

**macOS / Linux**
```bash
git clone https://github.com/MundoCode777/dataset-doctor ~/.claude/skills/dataset-doctor
pip install -r ~/.claude/skills/dataset-doctor/requirements.txt
```

Abre una nueva sesión de Claude Code y listo. Para actualizar, ejecuta `git pull` dentro de esa carpeta.

### Opción 2: Claude.ai o la app de escritorio de Claude

1. Descarga [`dist/dataset-doctor.skill`](dist/dataset-doctor.skill).
2. En Claude, ve a **Configuración → Capacidades → Skills** y sube el archivo.
3. Asegúrate de tener activada la ejecución de código.

### Opción 3: Solo el script, sin Claude

```bash
pip install Pillow numpy
python scripts/audit.py "ruta/a/mi_dataset" --out informe
```

## 🚀 Uso

Con la skill instalada, pídeselo a Claude en lenguaje natural:

> revisa mi dataset en `D:\tesis\imagenes` antes de entrenar

> mi modelo de sigatoka da 99.8% en test, ¿puede ser que haya fuga de datos?

> uní tres datasets de Kaggle de hojas de mango, ¿hay duplicados o clases repetidas?

Claude ejecuta la auditoría, revisa las miniaturas de los casos dudosos, te explica los problemas **ordenados por impacto** y te propone cómo arreglarlos. Nunca borra nada sin pedirte permiso.

## 🔍 Qué revisa

| Revisión | Qué detecta |
|---|---|
| 🔁 **Fuga entre particiones** | La misma foto en `train` y en `val/test`, aunque esté redimensionada, recomprimida, **girada o espejada** |
| 🏷️ **Conflicto de etiqueta** | La misma imagen en dos clases distintas |
| 👯 **Duplicados** | Exactos (byte a byte) y casi duplicados (hash perceptual) |
| ⚖️ **Desbalance** | Conteo por clase y por partición, relación mayor/menor, clases con muy pocas imágenes |
| 🔤 **Nombres parecidos** | `Black_ Sigatoka` vs `RESIZED BLACK SIGATOKA` vs `sigatoka` |
| 🪤 **Atajos** | Una clase que es casi toda de una resolución, formato, modo de color o brillo que el resto no tiene |
| 💥 **Archivos rotos** | Ilegibles, vacíos, o `.jpg` que en realidad son PNG |
| 🔍 **Calidad** | Imágenes diminutas, borrosas, muy oscuras o muy claras |
| ✂️ **División sin fugas** | `--make-split 70,15,15` genera `splits.csv`, estratificado y sin separar duplicados |

### Opciones del script

| Opción | Para qué |
|---|---|
| `--lang es\|en` | Idioma del informe (por defecto `es`) |
| `--out CARPETA` | Dónde guardar el informe (mejor fuera del dataset) |
| `--make-split 70,15,15` | Genera una división train/val/test sin fugas |
| `--threshold 6` | Sensibilidad de casi duplicados (más alto = más agresivo) |
| `--exclude carpeta1 carpeta2` | Carpetas que no son datos |
| `--min-class 50` | Por debajo de esta cantidad, una clase se marca como pequeña |
| `--no-transforms` | No buscar copias giradas o espejadas (más rápido) |

### Estructura que entiende

```
mi_dataset/              mi_dataset/
├── clase_a/             ├── train/          (también: entrenamiento, val,
├── clase_b/      o      │   ├── clase_a/     validacion, test, prueba...)
└── clase_c/             │   └── clase_b/
                         └── test/ ...
```

Ignora automáticamente las carpetas de código (`.git`, `node_modules`, entornos virtuales, proyectos con `package.json`).

### Qué genera

| Archivo | Contenido |
|---|---|
| `report.html` | Resumen visual con miniaturas de los grupos problemáticos |
| `report.md` | El mismo resumen en texto |
| `findings.json` | Todos los hallazgos en formato máquina |
| `images.csv` | Una fila por imagen: clase, partición, tamaño, brillo, nitidez y grupo de duplicado |
| `duplicates.csv` | Cada grupo de duplicados, indicando si cruza clases o particiones |
| `splits.csv` | Solo con `--make-split` |

## 🧪 Pruébalo en 30 segundos

```bash
cd examples
python make_demo_dataset.py demo_dataset
python ../scripts/audit.py demo_dataset --out demo_report
```

El dataset de demostración trae 10 problemas sembrados a propósito, y `dataset-doctor` los encuentra todos. Abre `demo_report/report.html` para verlo.

## ⚙️ Cómo funciona

- **Duplicados exactos:** SHA-256 de cada archivo.
- **Casi duplicados:** hash perceptual DCT de 64 bits, calculado sobre las 8 orientaciones (4 rotaciones × espejo) y confirmado con un hash de gradiente. Se comparan todos contra todos de forma vectorizada con numpy, y los pares se agrupan con union-find.
- **Atajos:** por cada clase, busca un valor de resolución, formato o modo de color que cubra al menos el 80% de la clase y como mucho el 10% del resto, o un brillo medio muy distinto.
- **División sin fugas:** asignación voraz por clase que mueve grupos completos de duplicados.
- **Velocidad:** unas 2.000 a 5.000 imágenes por minuto, en paralelo, en un portátil normal.

## 🤝 Contribuir

¿Encontraste un falso positivo o quieres una revisión nueva? Abre un *issue* o un *pull request*. Ideas pendientes: soporte para detección de objetos (YOLO/COCO), detección de imágenes con marcas de agua y exportar el informe a PDF.

Si te ahorró una tesis con métricas infladas, **deja una ⭐**: ayuda a que más gente la encuentre.

---

## 🌎 English

**dataset-doctor** is a Claude skill (and standalone Python script) that audits image-classification
datasets **before** you train. It finds train/test leakage (even with resized, rotated or mirrored copies),
images filed under two labels, exact and near duplicates, class imbalance, look-alike class names from
merged datasets, "shortcut" traits (a class that is all one resolution, format or brightness), corrupt
files and files whose format doesn't match their extension, and tiny, blurry or dark images. It can also
write a leak-free, stratified `splits.csv`. It is read-only, needs only Pillow and numpy, and produces an
HTML report with thumbnails.

```bash
# Claude Code
git clone https://github.com/MundoCode777/dataset-doctor ~/.claude/skills/dataset-doctor
pip install -r ~/.claude/skills/dataset-doctor/requirements.txt
# then ask Claude: "check my dataset in ./data before I train"

# Standalone
python scripts/audit.py path/to/dataset --out report --lang en --make-split 70,15,15
```

To use it on Claude.ai or the Claude desktop app, upload [`dist/dataset-doctor.skill`](dist/dataset-doctor.skill) under **Settings → Capabilities → Skills**.

---

<div align="center">

Hecho por **Luis Rodriguez** · Licencia [MIT](LICENSE)

</div>
