import argparse
import csv
from os import name
from pathlib import Path

import cv2
import numpy as np
import torch
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from common import CLASSES, MEAN, MODELS, RESULTS, STD, build_model

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
OK_COLOR = (80, 200, 80)
WARN_COLOR = (0, 165, 255)
PANEL_BG = (35, 35, 35)
VIEW = 400
PANEL = 320

DISPLAY_NAMES = {
    "nut_ran": "Nứt rạn",
    "tap_chat": "Tạp chất",
    "vet_loang": "Vết loang",
    "ro_mat": "Rỗ mặt",
    "vay_can": "Vảy cán",
    "xuoc": "Vết xước",
}


@lru_cache(maxsize=8)
def get_font(size, bold=False):
    filename = "arialbd.ttf" if bold else "arial.ttf"

    candidates = [
        Path("C:/Windows/Fonts") / filename,
        Path(filename),
        Path("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    ]

    for path in candidates:
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue

    raise RuntimeError("Không tìm thấy font hỗ trợ tiếng Việt")


class Classifier:
    def __init__(self, name="resnet18_strong", device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        path = MODELS / f"{name}.pt"

        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy mô hình: {path}")

        ckpt = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        if ckpt["classes"] != CLASSES:
            raise ValueError(f"Thứ tự nhãn không khớp: {name}")
        self.model = build_model(ckpt["arch"])
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()
        self.classes = ckpt["classes"]
        size = ckpt["img_size"]
        self.transform = transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ]
        )

    @torch.no_grad()
    def predict(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        x = self.transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        return torch.softmax(self.model(x), dim=1)[0].cpu().numpy()


def read_image(path):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)

        if data.size == 0:
            return None

        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    except (OSError, cv2.error):
        return None


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ok, buf = cv2.imencode(".png", image)

    if not ok:
        raise IOError(f"Không thể mã hóa ảnh: {path}")

    buf.tofile(str(path))


def list_images(source):
    source = Path(source)
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.suffix.lower() in EXTS)



def draw_result(bgr, probs, classes, threshold):
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    sure = conf >= threshold

    color = OK_COLOR if sure else WARN_COLOR
    rgb_color = tuple(reversed(color))

    view = cv2.resize(
        bgr,
        (VIEW, VIEW),
        interpolation=cv2.INTER_CUBIC
    )

    cv2.rectangle(
        view, (0, 0), (VIEW, 44),
        PANEL_BG, -1
    )

    cv2.rectangle(
        view, (0, 0), (VIEW - 1, VIEW - 1),
        color, 3
    )

    panel = np.full(
        (VIEW, PANEL, 3),
        PANEL_BG,
        dtype=np.uint8
    )

    order = np.argsort(-probs)

    for row, k in enumerate(order):
        y = 70 + row * 52
        bar = int(probs[k] * (PANEL - 24))

        bar_color = (
            color if k == idx
            else (150, 150, 150)
        )

        cv2.rectangle(
            panel,
            (12, y + 8),
            (PANEL - 12, y + 26),
            (65, 65, 65),
            -1
        )

        if bar > 0:
            cv2.rectangle(
                panel,
                (12, y + 8),
                (12 + bar, y + 26),
                bar_color,
                -1
            )

    canvas = np.hstack([view, panel])

    image = Image.fromarray(
        cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    )

    draw = ImageDraw.Draw(image)

    label = DISPLAY_NAMES.get(
        classes[idx],
        classes[idx]
    )

    status = (
        "TIN CẬY" if sure
        else "KHÔNG CHẮC CHẮN"
    )

    draw.text(
        (12, 10),
        f"{label} - {conf * 100:.1f}%",
        font=get_font(22, True),
        fill=rgb_color
    )

    draw.text(
        (VIEW + 12, 10),
        status,
        font=get_font(20, True),
        fill=rgb_color
    )

    draw.text(
        (VIEW + 12, 36),
        f"Ngưỡng tin cậy: {threshold:.2f}",
        font=get_font(13),
        fill=(180, 180, 180)
    )

    for row, k in enumerate(order):
        y = 70 + row * 52

        name = DISPLAY_NAMES.get(
            classes[k],
            classes[k]
        )

        draw.text(
            (VIEW + 12, y - 16),
            name,
            font=get_font(16),
            fill=(230, 230, 230)
        )

        draw.text(
            (VIEW + PANEL - 12, y - 16),
            f"{probs[k] * 100:.1f}%",
            font=get_font(16),
            fill=(230, 230, 230),
            anchor="ra"
        )

    return cv2.cvtColor(
        np.asarray(image),
        cv2.COLOR_RGB2BGR
    )



def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--model", default="resnet18_strong")
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--out", default=str(RESULTS / "predictions"))
    p.add_argument("--show", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    clf = Classifier(args.model)
    files = list_images(args.source)
    if not files:
        print("Khong tim thay anh trong:", args.source)
        return
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    known = 0
    correct = 0
    for path in files:
        bgr = read_image(path)
        if bgr is None:
            print("Khong doc duoc:", path)
            continue
        probs = clf.predict(bgr)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        pred = clf.classes[idx]
        true = path.parent.name if path.parent.name in clf.classes else ""
        uncertain = conf < args.threshold
        note = ""
        if true:
            known += 1
            correct += int(true == pred)
            if true != pred:
                note += " [SAI, that: " + true + "]"
        if uncertain:
            note += " [KHONG CHAC]"
        print(f"{path.name}: {pred} ({conf * 100:.1f}%){note}")
        rows.append([path.name, pred, round(conf, 4), uncertain, true])

        canvas = draw_result(bgr, probs, clf.classes, args.threshold)
        save_image(out_dir / f"{path.parent.name}_{path.stem}_pred.png", canvas)
        if args.show:
            cv2.imshow("Phan loai loi be mat thep can nong (nhan q de thoat)", canvas)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()

    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "predicted", "confidence", "uncertain", "true"])
        writer.writerows(rows)

    print(f"Tong: {len(rows)} anh | khong chac chan (< {args.threshold}): {sum(r[3] for r in rows)}")
    if known:
        print(f"Do chinh xac tren {known} anh co nhan: {correct}/{known} = {correct / known:.4f}")


if __name__ == "__main__":
    main()