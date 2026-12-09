
import csv
import time

import torch

from common import CLASSES, MODELS, RESULTS, build_model

NAMES = [
    "cnn_baseline",
    "cnn_noaug",
    "cnn_strong",
    "resnet18_ft",
    "resnet18_strong",
    "mobilenetv3_strong",
]

WARMUP = 20
RUNS = 100


def load(name, device):
    ckpt = torch.load(
        MODELS / f"{name}.pt",
        map_location=device,
        weights_only=True
    )

    if ckpt["classes"] != CLASSES:
        raise ValueError(f"Class order mismatch: {name}")

    model = build_model(ckpt["arch"])
    model.load_state_dict(ckpt["model_state"])

    return model.to(device).eval(), ckpt["img_size"]


@torch.no_grad()
def latency(model, size, device):
    x = torch.randn(1, 3, size, size, device=device)

    for _ in range(WARMUP):
        model(x)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(RUNS):
        model(x)

    if device.type == "cuda":
        torch.cuda.synchronize()

    return (time.perf_counter() - start) / RUNS * 1000


def main():
    devices = [torch.device("cpu")]

    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    rows = []

    print(f"CPU threads: {torch.get_num_threads()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Warmup: {WARMUP} | Runs: {RUNS} | Batch: 1")
    print()

    head = f"{'mo hinh':<22}{'tham so':>12}{'MB':>8}"
    head += "".join(f"{'ms ' + d.type:>12}" for d in devices)
    print(head)

    for name in NAMES:
        times = []

        for device in devices:
            model, size = load(name, device)
            times.append(latency(model, size, device))
            del model

        cpu_model, _ = load(name, torch.device("cpu"))
        params = sum(p.numel() for p in cpu_model.parameters())
        del cpu_model

        mb = (MODELS / f"{name}.pt").stat().st_size / 1e6

        row = {
            "model": name,
            "params": params,
            "size_mb": round(mb, 4),
        }

        for device, t in zip(devices, times):
            row[f"ms_{device.type}"] = round(t, 4)
            row[f"fps_{device.type}"] = round(1000 / t, 4)

        rows.append(row)

        print(
            f"{name:<22}{params:>12,}{mb:>8.2f}"
            + "".join(f"{t:>12.2f}" for t in times)
        )

    out_dir = RESULTS / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "benchmark.csv"

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nKet qua: {out_path}")


if __name__ == "__main__":
    main()
