
import csv
from pathlib import Path

from common import LABEL_MAP, CLASSES

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "processed"


def main():
    manifest = RESULTS / "split_manifest.csv"
    report = RESULTS / "split_report.txt"

    with manifest.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    assert len(rows) == 1799

    for row in rows:
        row["class"] = LABEL_MAP.get(row["class"], row["class"])

        assert row["class"] in CLASSES

        path = DATA / row["split"] / row["class"] / row["file"]

        if not path.is_file():
            raise FileNotFoundError(path)

    lines = report.read_text(encoding="utf-8").splitlines()
    updated = []

    for line in lines:
        parts = line.split()

        if len(parts) == 5 and parts[0] in LABEL_MAP:
            label = LABEL_MAP[parts[0]]
            train, val, test, total = map(int, parts[1:])

            line = (
                f"{label:<18}{train:>7}{val:>7}"
                f"{test:>7}{total:>7}"
            )

        updated.append(line)

    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    report.write_text(
        "\n".join(updated) + "\n",
        encoding="utf-8"
    )

    print(f"Manifest updated: {len(rows)} images")
    print("All manifest image paths exist: OK")
    print("Split report updated: OK")


if __name__ == "__main__":
    main()
