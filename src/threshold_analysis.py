
import csv

import numpy as np

from common import DATA, RESULTS, CLASSES
from infer import Classifier, list_images, read_image

NAMES = [
    "cnn_strong",
    "resnet18_strong",
    "mobilenetv3_strong",
]

THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def main():
    paths = list(list_images(DATA / "webcam"))

    if not paths:
        raise RuntimeError("Webcam dataset is empty")

    results = []

    for name in NAMES:
        clf = Classifier(name)

        if list(clf.classes) != CLASSES:
            raise ValueError(f"Class order mismatch: {name}")

        rows = []

        for path in paths:
            probs = clf.predict(read_image(path))
            idx = int(np.argmax(probs))

            rows.append((
                float(probs[idx]),
                clf.classes[idx] == path.parent.name,
                path.name
            ))

        conf = np.array([r[0] for r in rows])
        ok = np.array([r[1] for r in rows])

        print(f"\n=== {name} ===")
        print(f"Tong {len(rows)} anh | dung {int(ok.sum())}")

        print(
            f"{'nguong':>7}{'giu lai':>9}"
            f"{'ty le giu':>11}{'acc giu lai':>13}"
            f"{'sai con lai':>13}"
        )

        for t in THRESHOLDS:
            keep = conf >= t

            n = int(keep.sum())
            correct = int(ok[keep].sum())
            wrong = n - correct
            coverage = n / len(rows)
            accuracy = correct / n if n else None

            results.append({
                "model": name,
                "threshold": t,
                "total": len(rows),
                "accepted": n,
                "rejected": len(rows) - n,
                "coverage": coverage,
                "accepted_correct": correct,
                "accepted_wrong": wrong,
                "accepted_accuracy": accuracy,
            })

            acc_text = (
                f"{accuracy:.3f}"
                if accuracy is not None else "N/A"
            )

            print(
                f"{t:>7.2f}{n:>9}{coverage:>11.3f}"
                f"{acc_text:>13}{wrong:>13}"
            )

        print("Anh sai:")

        for c, good, filename in sorted(rows, reverse=True):
            if not good:
                print(f"  {filename}: do tin cay {c:.3f}")

        del clf

    out_dir = RESULTS / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "threshold_analysis.csv"

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nKet qua: {out_path}")


if __name__ == "__main__":
    main()
