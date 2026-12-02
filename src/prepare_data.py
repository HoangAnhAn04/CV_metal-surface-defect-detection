import csv
import hashlib
import random
import shutil
from collections import Counter

import cv2
import numpy as np

from common import DATA, RESULTS, ROOT, SEED

N_VAL = 45
N_TEST = 45
OBJ_VAL = 0.15
OBJ_TEST = 0.15
SIZE = 200
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ["train", "val", "test"]
NEU_MAP = {
    "crazing": "nut_ran",
    "inclusion": "tap_chat",
    "patches": "vet_loang",
    "pitted_surface": "ro_mat",
    "rolled-in_scale": "vay_can",
    "scratches": "xuoc",
}
NEU_SRC = ROOT / "data" / "NEU-DET"
SELF_SRC = ROOT / "data" / "raw_tuchup"
OLD_MANIFEST = ROOT / "archive_v1" / "results" / "split_manifest.csv"
REPORT = RESULTS / "split_report.txt"
MANIFEST = RESULTS / "split_manifest.csv"


def collect_neu():
    items = []
    for split in ["train", "validation"]:
        base = NEU_SRC / split / "images"
        for cls_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            for f in sorted(cls_dir.iterdir()):
                if f.suffix.lower() in EXTS:
                    items.append((cls_dir.name, f))
    return items


def pixel_hash(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return hashlib.md5(img.tobytes() + str(img.shape).encode()).hexdigest()


def remove_duplicates(items, log):
    seen = {}
    kept = []
    for cls, f in items:
        h = pixel_hash(f)
        if h in seen:
            log(f"Loai anh trung: {f.name} (giong {seen[h].name})")
            continue
        seen[h] = f
        kept.append((cls, f))
    return kept


def split_neu(items, rows, log):
    by_class = {}
    for cls, f in items:
        by_class.setdefault(cls, []).append(f)
    rng = random.Random(SEED)
    assigned = {}
    for cls in sorted(by_class):
        files = list(by_class[cls])
        rng.shuffle(files)
        parts = {
            "test": files[:N_TEST],
            "val": files[N_TEST:N_TEST + N_VAL],
            "train": files[N_TEST + N_VAL:],
        }
        new_cls = NEU_MAP[cls]
        for split, group in parts.items():
            out_dir = DATA / split / new_cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in group:
                name = "neu_" + f.name
                shutil.copy2(f, out_dir / name)
                rows.append([name, new_cls, split, "neu", ""])
                assigned[(cls, f.name)] = split
    if OLD_MANIFEST.exists():
        old = {}
        with open(OLD_MANIFEST, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                old[(r["class"], r["file"])] = r["split"]
        log("Chia tap NEU giong het lan truoc: " + str(old == assigned))
    else:
        log("Khong co manifest cu de doi chieu")


def collect_self():
    groups = {}
    if not SELF_SRC.exists():
        return groups
    for cls_dir in sorted(p for p in SELF_SRC.iterdir() if p.is_dir()):
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() in EXTS:
                code = f.stem.split("_")[0]
                groups.setdefault(cls_dir.name, {}).setdefault(code, []).append(f)
    return groups


def check_objects(groups):
    owner = {}
    for cls, objs in groups.items():
        for code in objs:
            if owner.setdefault(code, cls) != cls:
                raise SystemExit(f"Ma vat {code} xuat hien o ca lop {owner[code]} va lop {cls}")


def split_objects(codes, cls, rng, log):
    codes = sorted(codes)
    rng.shuffle(codes)
    n = len(codes)
    if n < 3:
        raise SystemExit(f"Lop {cls} chi co {n} vat, can it nhat 3 vat de chia train/val/test")
    if n < 10:
        log(f"Canh bao: lop {cls} chi co {n} vat, ket qua se dao dong manh")
    n_test = max(1, round(n * OBJ_TEST))
    n_val = max(1, round(n * OBJ_VAL))
    result = {}
    for i, code in enumerate(codes):
        if i < n_test:
            result[code] = "test"
        elif i < n_test + n_val:
            result[code] = "val"
        else:
            result[code] = "train"
    return result


def read_color(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def square_gray(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return cv2.resize(gray[y0:y0 + side, x0:x0 + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def write_png(path, image):
    ok, buf = cv2.imencode(".png", image)
    if ok:
        buf.tofile(str(path))


def add_self(groups, rows, log):
    check_objects(groups)
    rng = random.Random(SEED)
    for cls in sorted(groups):
        objs = groups[cls]
        plan = split_objects(objs.keys(), cls, rng, log)
        counts = Counter()
        for code, files in objs.items():
            split = plan[code]
            out_dir = DATA / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                bgr = read_color(f)
                if bgr is None:
                    log(f"Khong doc duoc: {f}")
                    continue
                name = "tc_" + f.stem + ".png"
                write_png(out_dir / name, square_gray(bgr))
                rows.append([name, cls, split, "tuchup", code])
                counts[split] += 1
        n_obj = Counter(plan.values())
        log(
            f"Tu chup, lop {cls}: vat train/val/test = {n_obj['train']}/{n_obj['val']}/{n_obj['test']}"
            f" | anh = {counts['train']}/{counts['val']}/{counts['test']}"
        )


def main():
    lines = []

    def log(text=""):
        print(text)
        lines.append(str(text))

    for name in SPLITS:
        target = DATA / name
        if target.exists():
            shutil.rmtree(target)

    rows = []
    items = collect_neu()
    log("NEU: tong anh goc " + str(len(items)))
    items = remove_duplicates(items, log)
    log("NEU: sau khi loai trung " + str(len(items)))
    split_neu(items, rows, log)

    groups = collect_self()
    if groups:
        add_self(groups, rows, log)
    else:
        log("Chua co anh tu chup trong data\\raw_tuchup, chi dung NEU")

    classes = sorted({r[1] for r in rows})
    count = Counter((r[1], r[2]) for r in rows)
    total = Counter()
    log("")
    log(f"{'lop':<12}{'train':>7}{'val':>7}{'test':>7}{'tong':>7}")
    for cls in classes:
        vals = [count[(cls, s)] for s in SPLITS]
        for s, v in zip(SPLITS, vals):
            total[s] += v
        log(f"{cls:<12}{vals[0]:>7}{vals[1]:>7}{vals[2]:>7}{sum(vals):>7}")
    log(f"{'TONG':<12}{total['train']:>7}{total['val']:>7}{total['test']:>7}{sum(total.values()):>7}")
    log("Theo nguon: " + str(dict(Counter(r[3] for r in rows))))
    log("Seed: " + str(SEED))

    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    with open(MANIFEST, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "class", "split", "source", "object"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()