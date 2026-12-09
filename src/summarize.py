import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS

ROB = RESULTS / "robustness"
OUT = RESULTS / "summary"
MODELS = [
    "cnn_baseline",
    "cnn_noaug",
    "cnn_strong",
    "resnet18_ft",
    "resnet18_strong",
    "mobilenetv3_strong",
]

NAMES = {
    "cnn_baseline": "CNN (augmentation cơ bản)",
    "cnn_noaug": "CNN (không augmentation)",
    "cnn_strong": "CNN (augmentation mạnh)",
    "resnet18_ft": "ResNet18 (augmentation cơ bản)",
    "resnet18_strong": "ResNet18 (augmentation mạnh)",
    "mobilenetv3_strong": "MobileNetV3 (augmentation mạnh)",
}
PERTURBS = ["none", "blur", "noise", "dark", "bright", "lowcontrast"]
PERTURB_VN = {
    "none": "Ảnh gốc",
    "blur": "Làm mờ",
    "noise": "Nhiễu",
    "dark": "Tối",
    "bright": "Sáng",
    "lowcontrast": "Tương phản thấp",
}

plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["font.size"] = 12


def get(model, split, perturb, folder):
    path = folder / f"{model}_{split}_{perturb}_metrics.json"

    if not path.exists():
        raise FileNotFoundError(f"Thieu file ket qua: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def show(title, header, rows):
    print(title)
    print("\t".join(header))
    for row in rows:
        print("\t".join(str(c) for c in row))
    print()


def table_main(split, folder, filename, title):
    header = [
        "Mô hình",
        "Đúng",
        "Tổng",
        "Accuracy (%)",
        "CI95 dưới (%)",
        "CI95 trên (%)",
        "Macro Precision (%)",
        "Macro Recall (%)",
        "Macro F1 (%)",
        "Sai",
    ]

    rows = []

    for m in MODELS:
        d = get(m, split, "none", folder)

        rows.append([
            NAMES[m],
            d["correct"],
            d["n"],
            round(d["accuracy"] * 100, 2),
            round(d["ci95_low"] * 100, 2),
            round(d["ci95_high"] * 100, 2),
            round(d["macro_precision"] * 100, 2),
            round(d["macro_recall"] * 100, 2),
            round(d["macro_f1"] * 100, 2),
            d["wrong"],
        ])

    write_csv(OUT / filename, header, rows)
    show(title, header, rows)


def table_robust():
    header = (
        ["Mô hình"]
        + [PERTURB_VN[p] for p in PERTURBS]
        + ["Trung bình 5 biến đổi (%)"]
    )

    rows = []

    for m in MODELS:
        vals = []

        for p in PERTURBS:
            d = get(m, "val", p, ROB)
            vals.append(d["accuracy"] * 100)

        row = (
            [NAMES[m]]
            + [round(v, 2) for v in vals]
            + [round(float(np.mean(vals[1:])), 2)]
        )

        rows.append(row)

    write_csv(OUT / "bang_do_ben.csv", header, rows)

    show(
        "ĐỘ BỀN TRÊN TẬP VALIDATION BỊ LÀM XẤU (accuracy %)",
        header,
        rows
    )


def fig_robust():
    fig, ax = plt.subplots(figsize=(12, 5.5))
    width = 0.8 / len(MODELS)
    x = np.arange(len(PERTURBS))
    hatches = ["", "//", "..", "xx", "\\\\", "++"]
    for i, m in enumerate(MODELS):
        vals = []
        for p in PERTURBS:
            d = get(m, "val", p, ROB)
            vals.append(d["accuracy"] * 100 if d else np.nan)
        ax.bar(
            x + (i - (len(MODELS) - 1) / 2) * width,
            vals,
            width,
            label=NAMES[m],
            hatch=hatches[i],
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([PERTURB_VN[p] for p in PERTURBS])
    ax.set_ylabel("Độ chính xác trên tập validation (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "hinh_do_ben.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_test_webcam():
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(MODELS))
    width = 0.36
    series = [
        ("test", RESULTS, "Tập test (ảnh NEU)", ""),
        ("webcam", ROB, "Ảnh webcam", "//"),
    ]
    for j, (split, folder, label, hatch) in enumerate(series):
        vals = []
        lows = []
        highs = []
        for m in MODELS:
            d = get(m, split, "none", folder)
            if d:
                a = d["accuracy"] * 100
                vals.append(a)
                lows.append(a - d["ci95_low"] * 100)
                highs.append(d["ci95_high"] * 100 - a)
            else:
                vals.append(np.nan)
                lows.append(0)
                highs.append(0)
        pos = x + (j - 0.5) * width
        ax.bar(
            pos,
            vals,
            width,
            yerr=[lows, highs],
            capsize=3,
            label=label,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.5,
        )
        for px, v in zip(pos, vals):
            if not np.isnan(v):
                ax.text(px, 2, f"{v:.1f}", ha="center", va="bottom", fontsize=10, color="white", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[m].replace(" (", "\n(") for m in MODELS], fontsize=10)
    ax.set_ylabel("Độ chính xác (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.1),
        ncol=2,
        frameon=False
    )
    fig.tight_layout()
    fig.savefig(OUT / "hinh_test_webcam.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_benchmark():
    path = OUT / "benchmark.csv"

    with path.open(encoding="utf-8-sig") as f:
        data = {
            row["model"]: row
            for row in csv.DictReader(f)
        }

    selected = [
        "cnn_strong",
        "resnet18_strong",
        "mobilenetv3_strong",
    ]

    labels = ["SimpleCNN", "ResNet18", "MobileNetV3"]
    x = np.arange(len(selected))

    cpu = [float(data[m]["ms_cpu"]) for m in selected]
    gpu = [float(data[m]["ms_cuda"]) for m in selected]
    params = [int(data[m]["params"]) / 1e6 for m in selected]
    sizes = [float(data[m]["size_mb"]) for m in selected]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    width = 0.35

    bars_cpu = axes[0].bar(
        x - width / 2, cpu, width,
        label="CPU", edgecolor="black"
    )

    bars_gpu = axes[0].bar(
        x + width / 2, gpu, width,
        label="GPU", hatch="//", edgecolor="black"
    )

    axes[0].bar_label(bars_cpu, fmt="%.2f", padding=3)
    axes[0].bar_label(bars_gpu, fmt="%.2f", padding=3)

    axes[0].set_title("Thời gian suy luận")
    axes[0].set_ylabel("Thời gian (ms)")
    axes[0].legend()
    axes[0].set_ylim(0, max(cpu + gpu) * 1.25)

    bars = axes[1].bar(x, params, edgecolor="black")
    axes[1].bar_label(bars, fmt="%.2f", padding=3)
    axes[1].set_title("Số lượng tham số")
    axes[1].set_ylabel("Triệu tham số")
    axes[1].set_ylim(0, max(params) * 1.25)

    bars = axes[2].bar(x, sizes, edgecolor="black")
    axes[2].bar_label(bars, fmt="%.2f", padding=3)
    axes[2].set_title("Dung lượng checkpoint")
    axes[2].set_ylabel("Dung lượng (MB)")
    axes[2].set_ylim(0, max(sizes) * 1.25)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(
        OUT / "hinh_benchmark.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def fig_threshold():
    path = OUT / "threshold_analysis.csv"

    with path.open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))

    selected = [
        "cnn_strong",
        "resnet18_strong",
        "mobilenetv3_strong",
    ]

    labels = ["SimpleCNN", "ResNet18", "MobileNetV3"]
    markers = ["o", "s", "^"]
    linestyles = ["-", "--", "-."]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for i, model in enumerate(selected):
        rows = sorted(
            [r for r in data if r["model"] == model],
            key=lambda r: float(r["threshold"])
        )

        if not rows:
            raise ValueError(f"Missing threshold results: {model}")

        thresholds = [float(r["threshold"]) for r in rows]

        coverage = [
            float(r["coverage"]) * 100
            for r in rows
        ]

        accuracy = [
            float(r["accepted_accuracy"]) * 100
            if r["accepted_accuracy"] else np.nan
            for r in rows
        ]

        axes[0].plot(
            thresholds,
            accuracy,
            marker=markers[i],
            linestyle=linestyles[i],
            label=labels[i],
        )

        axes[1].plot(
            thresholds,
            coverage,
            marker=markers[i],
            linestyle=linestyles[i],
            label=labels[i],
        )

    axes[0].set_title("Độ chính xác trên ảnh được chấp nhận")
    axes[0].set_ylabel("Độ chính xác (%)")

    axes[1].set_title("Tỷ lệ ảnh được chấp nhận")
    axes[1].set_ylabel("Coverage (%)")

    for ax in axes:
        ax.set_xlabel("Ngưỡng tin cậy")
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
        ax.tick_params(axis="x", labelrotation=30)
        ax.set_ylim(0, 105)
        ax.axvline(
            0.9,
            color="gray",
            linestyle=":",
            linewidth=1
        )
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(
        OUT / "hinh_threshold.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    table_main(
        "test", RESULTS, "bang_test.csv",
        "KẾT QUẢ TRÊN TẬP TEST"
    )

    table_robust()

    table_main(
        "webcam", ROB, "bang_webcam.csv",
        "KẾT QUẢ TRÊN ẢNH WEBCAM"
    )

    fig_robust()
    fig_test_webcam()
    fig_benchmark()
    fig_threshold()

    print("Đã lưu vào:", OUT)


if __name__ == "__main__":
    main()