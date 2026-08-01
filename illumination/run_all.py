"""Barcha bosqichlarni ketma-ket ishga tushiruvchi orkestrator.

Colab uchun mo'ljallangan: data Drive'da, kod Drive'da, natijalar Drive'da,
lekin o'qish/yozish `/content` (lokal SSD) da ketadi — Drive'dan minglab kichik
faylni o'qish o'qitishning o'zidan uzoqroq davom etadi.

Colabda bitta buyruq:
    !python /content/drive/MyDrive/illumination/code/illumination/run_all.py \
        --data-dir /content/drive/MyDrive/data_1 \
        --out-dir /content/drive/MyDrive/illumination/outputs

Bosqichlar: prepare -> diagnose -> baseline -> train -> predict
Ayrimlarini tanlash:
    --stages diagnose,baseline
    --stages train,predict --train-folds all
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALL_STAGES = ["prepare", "diagnose", "baseline", "train", "predict"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Illumination pipeline — hamma bosqich ketma-ket")
    p.add_argument("--data-dir", required=True, help="train/ va test/ ni o'z ichiga olgan katalog")
    p.add_argument("--out-dir", default="outputs", help="checkpointlar (Drive'da bo'lgani ma'qul)")
    p.add_argument("--work-dir", default="/content/dataset",
                   help="Data Drive'da bo'lsa shu yerga ko'chiriladi. '' = ko'chirilmasin")
    p.add_argument("--stages", default="all",
                   help=f"vergul bilan: {','.join(ALL_STAGES)} yoki 'all'")
    p.add_argument("--model", default="tf_efficientnet_b0")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--train-folds", default="0", help="'0' (tez) | '0,1,2' | 'all'")
    p.add_argument("--num-workers", type=int, default=2, help="Colabda 2 vCPU")
    p.add_argument("--brightness-aug", type=float, default=0.0)
    p.add_argument("--no-pretrained", action="store_true",
                   help="Internetsiz muhitda ImageNet og'irliklarini yuklamaslik uchun")
    p.add_argument("--tta", action="store_true", default=True)
    p.add_argument("--no-tta", dest="tta", action="store_false")
    p.add_argument("--keep-going", action="store_true",
                   help="Bosqich xato bersa ham keyingisiga o'tish")
    return p.parse_args()


def run(cmd: list[str], title: str) -> bool:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)
    print("$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    result = subprocess.run(cmd)
    dt = time.time() - t0
    status = "OK" if result.returncode == 0 else f"XATO (kod {result.returncode})"
    print(f"\n--- {title}: {status}, {dt / 60:.1f} daqiqa ---", flush=True)
    return result.returncode == 0


def prepare_data(src: Path, work_dir: str) -> Path:
    """Data Drive'da bo'lsa lokal diskka ko'chiradi va ishlatiladigan yo'lni qaytaradi."""
    if not work_dir:
        return src
    if "/drive/" not in str(src):
        print(f"Data allaqachon lokal diskda: {src}")
        return src

    dst = Path(work_dir)
    if (dst / "train").is_dir() and (dst / "test").is_dir():
        print(f"Lokal nusxa mavjud: {dst}")
        return dst

    print(f"Drive -> lokal disk ko'chirilmoqda: {src} -> {dst}")
    print("  (bir necha daqiqa; keyingi bosqichlar shu tufayli ancha tez ketadi)")
    t0 = time.time()
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    print(f"  Tayyor, {(time.time() - t0) / 60:.1f} daqiqa")
    return dst


def main() -> None:
    args = parse_args()

    stages = ALL_STAGES if args.stages.strip().lower() == "all" else [
        s.strip() for s in args.stages.split(",") if s.strip()
    ]
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise SystemExit(f"Noma'lum bosqich: {unknown}. Mumkin: {ALL_STAGES}")

    src = Path(args.data_dir).expanduser()
    if not (src / "train").is_dir():
        raise SystemExit(f"'{src}/train' topilmadi — --data-dir ni tekshiring.")

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Diagnostika va kesh natijalari ham Drive'da qolsin (sessiya uzilsa yo'qolmasin)
    artifacts = out_dir.parent if out_dir.name == "outputs" else out_dir
    montage = artifacts / "diagnose_samples.png"
    cache = artifacts / "feat_cache"
    submission = artifacts / "submission.csv"

    data = prepare_data(src, args.work_dir) if "prepare" in stages else src
    py = sys.executable

    print(f"\nDATA   = {data}")
    print(f"OUT    = {out_dir}")
    print(f"Bosqichlar: {[s for s in stages if s != 'prepare']}")

    results: dict[str, bool] = {}

    if "diagnose" in stages:
        results["diagnose"] = run(
            [py, str(HERE / "diagnose.py"), "--data-dir", str(data),
             "--out-montage", str(montage)],
            "1/4 DIAGNOSTIKA — label nimaga bog'liq?",
        )
        if results["diagnose"]:
            print(f"Montaj: {montage}  <- ochib ko'ring")
        if not results["diagnose"] and not args.keep_going:
            raise SystemExit("Diagnostika xato berdi.")

    if "baseline" in stages:
        results["baseline"] = run(
            [py, str(HERE / "baseline_v2.py"), "--data-dir", str(data),
             "--ablation", "--importance",
             "--cache-dir", str(cache),
             "--out", str(artifacts / "baseline_v2_submission.csv")],
            "2/4 FEATURE ABLATSIYASI — qaysi guruh signal olib yuradi?",
        )
        if not results["baseline"] and not args.keep_going:
            raise SystemExit("Baseline xato berdi.")

    if "train" in stages:
        cmd = [py, str(HERE / "train.py"), "--data-dir", str(data),
               "--out-dir", str(out_dir),
               "--model", args.model, "--img-size", str(args.img_size),
               "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
               "--folds", str(args.folds), "--train-folds", args.train_folds,
               "--num-workers", str(args.num_workers)]
        if args.brightness_aug > 0:
            cmd += ["--brightness-aug", str(args.brightness_aug)]
        if args.no_pretrained:
            cmd.append("--no-pretrained")
        results["train"] = run(cmd, f"3/4 CNN O'QITISH — foldlar: {args.train_folds}")
        if not results["train"] and not args.keep_going:
            raise SystemExit("O'qitish xato berdi.")

    if "predict" in stages:
        ckpts = sorted(out_dir.glob("*_best.pt"))
        if not ckpts:
            print(f"\nCheckpoint topilmadi ({out_dir}) — inference o'tkazib yuborildi.")
            results["predict"] = False
        else:
            print(f"\nAnsambl uchun {len(ckpts)} ta checkpoint: {[c.name for c in ckpts]}")
            cmd = [py, str(HERE / "predict.py"), "--data-dir", str(data),
                   "--ckpt-dir", str(out_dir), "--out", str(submission),
                   "--num-workers", str(args.num_workers)]
            if args.tta:
                cmd.append("--tta")
            results["predict"] = run(cmd, "4/4 INFERENCE — submission")
            if results["predict"]:
                print(f"Submission: {submission}")

    print(f"\n{'=' * 70}\nYAKUN\n{'=' * 70}")
    for stage, ok in results.items():
        print(f"  {stage:<10} {'OK' if ok else 'XATO'}")
    if all(results.values()):
        print(f"\nHammasi bajarildi. Natijalar: {artifacts}")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
