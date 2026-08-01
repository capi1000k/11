"""Drive'da doimiy yashaydigan ish notebookini generatsiya qiladi.

Colabda `/content` har yangi sessiyada tozalanadi. Shuning uchun:
  * kod       -> Drive'dagi git klonda (bir marta klonlanadi, keyin `git pull`)
  * data      -> Drive'da BITTA zip (yangi sessiyada /content ga ochiladi)
  * checkpoint-> Drive'da

Notebook idempotent: birinchi ishga tushirishda Drive strukturasini quradi,
keyingilarida faqat zipni ochib, ishni davom ettiradi.

Generatsiya:
    python colab/build_run_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "illumination_run.ipynb"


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


cells = [
    md(
        "# Image Illumination Classification — Drive'da doimiy ish muhiti",
        "",
        "**Muammo:** Colabda `/content` har yangi sessiyada tozalanadi — data va kod yo'qoladi.",
        "",
        "**Yechim:** hammasi Drive'da yashaydi, `/content` faqat tez ishchi nusxa:",
        "",
        "| Nima | Qayerda | Har sessiyada |",
        "|---|---|---|",
        "| Kod (`.py`) | `MyDrive/illumination/code` | `git pull` (ixtiyoriy) |",
        "| Data | `MyDrive/illumination/dataset.zip` | `/content` ga ochiladi (~1 daqiqa) |",
        "| Checkpointlar | `MyDrive/illumination/outputs` | joyida qoladi |",
        "",
        "> **Muhim:** bu notebookni GitHub'dan emas, **Drive'dan** oching.",
        "> Birinchi marta: `File -> Save a copy in Drive`. Keyin doim o'sha nusxani oching.",
    ),
    md("## 1. Drive'ni ulash"),
    code(
        "from google.colab import drive",
        "drive.mount('/content/drive')",
        "",
        "import os, glob, shutil, subprocess",
        "",
        "BASE = '/content/drive/MyDrive/illumination'",
        "REPO = f'{BASE}/code'",
        "ZIP  = f'{BASE}/dataset.zip'",
        "OUT  = f'{BASE}/outputs'",
        "DATA = '/content/dataset'   # har sessiyada zipdan ochiladi",
        "",
        "os.makedirs(BASE, exist_ok=True)",
        "os.makedirs(OUT, exist_ok=True)",
        "print('BASE =', BASE)",
    ),
    md(
        "## 2. Kod — Drive'ga bir marta klonlanadi",
        "",
        "Token faqat **birinchi** ishga tushirishda so'raladi. Keyingi sessiyalarda klon",
        "Drive'da turgani uchun so'ralmaydi.",
        "",
        "Token: GitHub -> Settings -> Developer settings -> Personal access tokens ->",
        "Fine-grained -> `capi1000k/11` ga `Contents: Read`.",
        "(Repo public bo'lsa token umuman kerak emas.)",
    ),
    code(
        "if os.path.isdir(f'{REPO}/illumination'):",
        "    print('Kod Drive\\'da bor. Yangilash uchun:')",
        "    r = subprocess.run(['git', '-C', REPO, 'pull', '--quiet'], capture_output=True, text=True)",
        "    print('  git pull ->', 'ok' if r.returncode == 0 else r.stderr.strip()[:200])",
        "else:",
        "    from getpass import getpass",
        "    tok = getpass('GitHub token (public repo bo\\'lsa bo\\'sh qoldiring): ').strip()",
        "    url = f'https://{tok}@github.com/capi1000k/11.git' if tok else 'https://github.com/capi1000k/11.git'",
        "    r = subprocess.run(['git', 'clone', '--quiet', url, REPO], capture_output=True, text=True)",
        "    del tok, url",
        "    assert r.returncode == 0, r.stderr[:400]",
        "    print('Klonlandi ->', REPO)",
        "",
        "CODE = f'{REPO}/illumination'",
        "print(sorted(os.listdir(CODE)))",
    ),
    md(
        "## 3. Data — Drive'da zip holida",
        "",
        "Minglab kichik faylni Drive'dan o'qish juda sekin, bitta zipni o'qish esa tez.",
        "Quyidagi katak **bir marta** zip yasaydi (data Drive'da papka holida bo'lsa),",
        "keyingi sessiyalarda shu zipdan foydalanadi.",
    ),
    code(
        "def find_dataset(roots):",
        "    \"\"\"train/ va test/ saqlaydigan papkani qidiradi.\"\"\"",
        "    for root in roots:",
        "        if not os.path.isdir(root):",
        "            continue",
        "        for depth in ('', '/*', '/*/*'):",
        "            for d in sorted(glob.glob(f'{root}{depth}')):",
        "                if os.path.isdir(f'{d}/train') and os.path.isdir(f'{d}/test'):",
        "                    return d",
        "    return None",
        "",
        "if not os.path.exists(ZIP):",
        "    src = find_dataset(['/content', '/content/drive/MyDrive'])",
        "    assert src, ('Data topilmadi. Dataset papkasini (train/ + test/) Drive\\'ga '",
        "                 'yuklang yoki /content ga oching, keyin shu katakni qayta ishga tushiring.')",
        "    print('Data topildi:', src)",
        "    print('Zip yasalmoqda (bir marta, bir necha daqiqa)...')",
        "    shutil.make_archive(ZIP[:-4], 'zip', src)",
        "    print('Yaratildi:', ZIP, f'({os.path.getsize(ZIP)/1e6:.0f} MB)')",
        "else:",
        "    print('Zip bor:', ZIP, f'({os.path.getsize(ZIP)/1e6:.0f} MB)')",
    ),
    md("### Har sessiyada: zipni lokal diskka ochish (~1 daqiqa)"),
    code(
        "if not os.path.isdir(f'{DATA}/train'):",
        "    shutil.rmtree(DATA, ignore_errors=True)",
        "    os.makedirs(DATA, exist_ok=True)",
        "    !unzip -q '{ZIP}' -d '{DATA}'",
        "",
        "# Zip ichida bitta o'rov papka bo'lishi mumkin — normalizatsiya qilamiz",
        "if not os.path.isdir(f'{DATA}/train'):",
        "    inner = find_dataset([DATA])",
        "    assert inner, 'Zip ichida train/ topilmadi'",
        "    DATA = inner",
        "",
        "print('DATA =', DATA)",
        "for c in sorted(os.listdir(f'{DATA}/train')):",
        "    print(f'  {c:<8}', len(os.listdir(f'{DATA}/train/{c}')), 'ta rasm')",
        "print('  test    ', len(os.listdir(f'{DATA}/test')), 'ta rasm')",
    ),
    md("## 4. Muhit"),
    code(
        "!nvidia-smi -L",
        "!pip install -q timm",
        "import torch, timm",
        "print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| timm:', timm.__version__)",
        "if not torch.cuda.is_available():",
        "    print('\\nOGOHLANTIRISH: Runtime -> Change runtime type -> T4 GPU')",
    ),
    md(
        "## 5. Diagnostika",
        "",
        "Gistogramma baseline 0.47 accuracy bergan (tasodifiy 0.33) — global yorqinlik",
        "label emasligini ko'rsatadi. Bu qadam sababni o'lchaydi.",
    ),
    code(
        "%cd {CODE}",
        "!python diagnose.py --data-dir \"{DATA}\" --out-montage /content/diagnose_samples.png",
    ),
    md("### Montaj — sinflarni ko'z bilan ajrata olasizmi?"),
    code(
        "from IPython.display import Image, display",
        "display(Image('/content/diagnose_samples.png'))",
    ),
    md(
        "## 6. Feature ablatsiyasi",
        "",
        "| Eng kuchli guruh | Nimani anglatadi |",
        "|---|---|",
        "| `global` / `hist` | Ekspozitsiya muhim, chiziqli model sig'imi yetmagan |",
        "| `spatial` | Label lokal yoritishga bog'liq -> CNN yutadi |",
        "| `texture` / `color` | Yoritish bilvosita (shovqin, rang) sezilyapti |",
        "| `structure` | **Ogohlantiruvchi**: label kontentga bog'liq |",
        "| Hammasi ~0.35-0.45 | Labellar shovqinli yoki sub'ektiv |",
        "",
        "Feature kesh Drive'da — keyingi sessiyada qayta hisoblanmaydi.",
    ),
    code(
        "!python baseline_v2.py --data-dir \"{DATA}\" \\",
        "  --ablation --importance \\",
        "  --cache-dir \"{BASE}/feat_cache\" \\",
        "  --out \"{BASE}/baseline_v2_submission.csv\"",
    ),
    md("## 7. CNN — bitta fold (T4 da ~10-15 daqiqa)"),
    code(
        "MODEL, IMG_SIZE, EPOCHS, BATCH_SIZE = 'tf_efficientnet_b0', 224, 10, 32",
        "",
        "!python train.py --data-dir \"{DATA}\" \\",
        "  --model {MODEL} --img-size {IMG_SIZE} \\",
        "  --epochs {EPOCHS} --batch-size {BATCH_SIZE} \\",
        "  --folds 5 --train-folds 0 \\",
        "  --num-workers 2 \\",
        "  --out-dir \"{OUT}\"",
    ),
    md(
        "## 8. To'liq 5-fold ansambl",
        "",
        "Checkpointlar Drive'da bo'lgani uchun sessiya uzilsa tugagan foldlar saqlanadi.",
        "Uzilgandan keyin: 1-4 kataklarni qayta ishga tushiring, so'ng qolgan foldlarni",
        "`--train-folds 2,3,4` ko'rinishida davom ettiring.",
    ),
    code(
        "FOLDS = 'all'   # yoki uzilishdan keyin: '2,3,4'",
        "",
        "!python train.py --data-dir \"{DATA}\" \\",
        "  --model {MODEL} --img-size {IMG_SIZE} \\",
        "  --epochs {EPOCHS} --batch-size {BATCH_SIZE} \\",
        "  --folds 5 --train-folds {FOLDS} \\",
        "  --num-workers 2 \\",
        "  --out-dir \"{OUT}\"",
    ),
    md("### Qaysi foldlar tayyor?"),
    code(
        "import json",
        "print(sorted(f for f in os.listdir(OUT) if f.endswith('.pt')))",
        "meta = f'{OUT}/meta.json'",
        "if os.path.exists(meta):",
        "    print(json.dumps(json.load(open(meta))['scores'], indent=2))",
    ),
    md("## 9. Submission"),
    code(
        "!python predict.py --data-dir \"{DATA}\" \\",
        "  --ckpt-dir \"{OUT}\" \\",
        "  --out \"{BASE}/submission.csv\" \\",
        "  --num-workers 2 --tta",
    ),
    code(
        "import pandas as pd",
        "sub = pd.read_csv(f'{BASE}/submission.csv')",
        "print(sub.shape)",
        "display(sub.head())",
        "print(sub['label'].value_counts())",
        "",
        "from google.colab import files",
        "files.download(f'{BASE}/submission.csv')",
    ),
    md(
        "---",
        "## Yangi sessiya boshlanganda",
        "",
        "1-4 kataklarni ishga tushiring (~2 daqiqa) — kod, data va checkpointlar joyida bo'ladi.",
        "Hech narsa qaytadan yuklanmaydi.",
        "",
        "| Muammo | Yechim |",
        "|---|---|",
        "| Kod eskirgan | 2-katak avtomatik `git pull` qiladi |",
        "| Datani almashtirmoqchiman | Drive'dagi `illumination/dataset.zip` ni o'chiring, 3-katakni qayta ishga tushiring |",
        "| `CUDA out of memory` | `BATCH_SIZE = 16` yoki `IMG_SIZE = 192` |",
        "| Noldan boshlamoqchiman | Drive'dagi `illumination/outputs` ni o'chiring |",
    ),
]

nb = {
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
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(f"Yozildi: {OUT}")
