"""illumination/*.py dan o'zi-yetarli Colab notebook generatsiya qiladi.

Notebook kod fayllarini %%writefile orqali o'zi yozadi, shuning uchun Colabda
git clone ham, GitHub token ham kerak emas — `Run all` yetarli.

Qayta generatsiya (kod o'zgargandan keyin):
    python colab/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "illumination"
OUT = ROOT / "colab" / "illumination_all_in_one.ipynb"

MODULES = ["common.py", "train.py", "predict.py", "diagnose.py", "baseline.py", "baseline_v2.py"]


def md(*lines: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]}


def code(*lines: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [l + "\n" for l in lines],
    }


def writefile_cell(name: str) -> dict:
    body = (SRC / name).read_text().rstrip("\n")
    return code(f"%%writefile /content/illumination/{name}", *body.split("\n"))


def build() -> dict:
    cells: list[dict] = [
        md(
            "# Image Illumination Classification — hammasi bitta notebookda",
            "",
            "bright / dark / normal sinflari uchun to'liq pipeline: diagnostika, feature ablatsiyasi,",
            "CNN o'qitish va submission.",
            "",
            "**Runtime -> Change runtime type -> T4 GPU** ni tanlang, keyin **Runtime -> Run all**.",
            "",
            "Kod fayllari shu notebookning o'zidan yoziladi — git clone ham, token ham kerak emas.",
        ),
        md("## 0. Sozlamalar"),
        code(
            "# To'liq 5-fold ansambl ~1-1.5 soat oladi. `Run all` da o'tkazib yuborilsin uchun False.",
            "# Bitta fold natijasi qoniqarli bo'lgach, buni True qilib o'sha katakni qayta ishga tushiring.",
            "RUN_FULL_ENSEMBLE = False",
            "",
            "MODEL = 'tf_efficientnet_b0'",
            "IMG_SIZE = 224",
            "EPOCHS = 10",
            "BATCH_SIZE = 32",
        ),
        md("## 1. Muhit"),
        code(
            "!nvidia-smi -L",
            "!pip install -q timm",
            "",
            "import torch, timm",
            "print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| timm:', timm.__version__)",
            "if not torch.cuda.is_available():",
            "    print('\\nOGOHLANTIRISH: GPU yo‘q. Runtime -> Change runtime type -> T4 GPU')",
        ),
        md("## 2. Kod fayllarini yozish"),
        code("import os", "os.makedirs('/content/illumination', exist_ok=True)"),
    ]

    for name in MODULES:
        cells.append(writefile_cell(name))

    cells += [
        code("!ls -la /content/illumination"),
        md(
            "## 3. Datani topish",
            "",
            "`train/` va `test/` saqlaydigan papkani `/content` va Drive ichidan avtomatik qidiradi.",
            "Data Drive'da bo'lsa, lokal diskka ko'chiriladi — Drive'dan minglab kichik faylni",
            "o'qish o'qitishning o'zidan uzoqroq davom etadi.",
        ),
        code(
            "import glob, shutil",
            "",
            "def find_dataset(roots=('/content', '/content/drive/MyDrive')):",
            "    for root in roots:",
            "        if not os.path.isdir(root):",
            "            continue",
            "        for depth in ('', '/*', '/*/*'):",
            "            for d in sorted(glob.glob(f'{root}{depth}')):",
            "                if os.path.isdir(f'{d}/train') and os.path.isdir(f'{d}/test'):",
            "                    return d",
            "    return None",
            "",
            "src = find_dataset()",
            "if src is None:",
            "    # Drive ulanmagan bo'lsa ulaymiz va qayta qidiramiz",
            "    from google.colab import drive",
            "    drive.mount('/content/drive')",
            "    src = find_dataset()",
            "",
            "assert src, ('train/ va test/ saqlaydigan papka topilmadi. '",
            "             'Datani /content ga yoki Drive\\'ga joylashtiring.')",
            "print('Topildi:', src)",
            "",
            "# Drive'da bo'lsa lokal diskka ko'chiramiz",
            "if src.startswith('/content/drive'):",
            "    DATA = '/content/dataset'",
            "    if not os.path.isdir(f'{DATA}/train'):",
            "        print('Lokal diskka ko‘chirilmoqda (bir necha daqiqa)...')",
            "        shutil.rmtree(DATA, ignore_errors=True)",
            "        shutil.copytree(src, DATA)",
            "else:",
            "    DATA = src",
            "",
            "print('DATA =', DATA)",
            "for c in sorted(os.listdir(f'{DATA}/train')):",
            "    print(f'  {c:<8}', len(os.listdir(f'{DATA}/train/{c}')), 'ta rasm')",
            "print('  test    ', len(os.listdir(f'{DATA}/test')), 'ta rasm')",
        ),
        code(
            "# Checkpointlar Drive'ga yoziladi — Colab sessiyasi uzilsa ham saqlanib qoladi",
            "if os.path.isdir('/content/drive/MyDrive'):",
            "    OUT = '/content/drive/MyDrive/illumination_outputs'",
            "else:",
            "    OUT = '/content/outputs'",
            "    print('Drive ulanmagan — checkpointlar sessiya bilan yo‘qoladi.')",
            "os.makedirs(OUT, exist_ok=True)",
            "print('OUT =', OUT)",
        ),
        md(
            "## 4. Diagnostika — label aslida nimaga bog'liq?",
            "",
            "Gistogramma baseline 0.47 accuracy bergan (tasodifiy 0.33). Bu global yorqinlik",
            "label emasligini ko'rsatadi: agar shunday bo'lganida `bright` eng oson sinf bo'lardi,",
            "u esa eng yomon chiqdi. Bu qadam qaysi gipoteza to'g'ri ekanini o'lchaydi.",
        ),
        code(
            "%cd /content/illumination",
            "!python diagnose.py --data-dir \"{DATA}\" --out-montage /content/diagnose_samples.png",
        ),
        md(
            "### Montaj — eng muhim qadam",
            "",
            "Har sinfdan 6 ta rasm. **Agar siz sinflarni ko'z bilan ajrata olmasangiz, model ham ajrata olmaydi** —",
            "u holda 0.47 modelning aybi emas, masalaning tabiati.",
        ),
        code(
            "from IPython.display import Image, display",
            "display(Image('/content/diagnose_samples.png'))",
        ),
        md(
            "## 5. Feature ablatsiyasi — qaysi guruh signal olib yuradi?",
            "",
            "| Eng kuchli guruh | Nimani anglatadi |",
            "|---|---|",
            "| `global` / `hist` | Ekspozitsiya muhim, chiziqli model sig'imi yetmagan |",
            "| `spatial` | Label lokal yoritishga bog'liq (soya, backlight) -> CNN yutadi |",
            "| `texture` / `color` | Yoritish bilvosita (shovqin, rang harorati) sezilyapti |",
            "| `structure` | **Ogohlantiruvchi**: label kontentga bog'liq, yoritishga emas |",
            "| Hammasi ~0.35-0.45 | Labellar shovqinli yoki sub'ektiv |",
        ),
        code(
            "!python baseline_v2.py --data-dir \"{DATA}\" \\",
            "  --ablation --importance \\",
            "  --cache-dir /content/feat_cache \\",
            "  --out /content/baseline_v2_submission.csv",
        ),
        md(
            "## 6. CNN — bitta fold",
            "",
            "T4 da ~10-15 daqiqa. Pipeline ishlashini va OOF F1 darajasini ko'rish uchun.",
        ),
        code(
            "!python train.py --data-dir \"{DATA}\" \\",
            "  --model {MODEL} --img-size {IMG_SIZE} \\",
            "  --epochs {EPOCHS} --batch-size {BATCH_SIZE} \\",
            "  --folds 5 --train-folds 0 \\",
            "  --num-workers 2 \\",
            "  --out-dir \"{OUT}\"",
        ),
        md(
            "## 7. To'liq 5-fold ansambl",
            "",
            "Yuqoridagi OOF F1 qoniqarli bo'lsa, `RUN_FULL_ENSEMBLE = True` qilib shu katakni",
            "qayta ishga tushiring (~1-1.5 soat). Checkpointlar Drive'da bo'lgani uchun sessiya",
            "uzilsa tugagan foldlar saqlanadi — qolganini `--train-folds 1,2,3,4` bilan davom ettirasiz.",
        ),
        code(
            "if RUN_FULL_ENSEMBLE:",
            "    !python train.py --data-dir \"{DATA}\" \\",
            "      --model {MODEL} --img-size {IMG_SIZE} \\",
            "      --epochs {EPOCHS} --batch-size {BATCH_SIZE} \\",
            "      --folds 5 --train-folds all \\",
            "      --num-workers 2 \\",
            "      --out-dir \"{OUT}\"",
            "else:",
            "    print('O‘tkazib yuborildi. RUN_FULL_ENSEMBLE = True qilib qayta ishga tushiring.')",
        ),
        md("## 8. Inference va submission"),
        code(
            "!python predict.py --data-dir \"{DATA}\" \\",
            "  --ckpt-dir \"{OUT}\" \\",
            "  --out /content/submission.csv \\",
            "  --num-workers 2 --tta",
        ),
        code(
            "import pandas as pd",
            "sub = pd.read_csv('/content/submission.csv')",
            "print(sub.shape)",
            "display(sub.head())",
            "print(sub['label'].value_counts())",
        ),
        code(
            "from google.colab import files",
            "files.download('/content/submission.csv')",
        ),
        md(
            "---",
            "## Muammolar",
            "",
            "| Muammo | Yechim |",
            "|---|---|",
            "| Sessiya uzildi | 0-3 kataklarni qayta ishga tushiring, keyin `--train-folds` bilan qolgan foldlarni |",
            "| `CUDA out of memory` | `BATCH_SIZE = 16` yoki `IMG_SIZE = 192` |",
            "| Sekin o'qiyapti | `DATA` `/content` da ekanini tekshiring, `/content/drive` da emas |",
            "| GPU berilmadi | `Runtime -> Change runtime type -> T4 GPU` |",
            "| Kattaroq model | `MODEL = 'tf_efficientnetv2_s'`, `IMG_SIZE = 300`, `BATCH_SIZE = 16` |",
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1))
    print(f"Yozildi: {OUT}")
