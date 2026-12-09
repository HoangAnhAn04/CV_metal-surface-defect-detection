
from pathlib import Path

import torch

from common import CLASSES, LABEL_MAP


def main():
    paths = sorted(Path("models").glob("*.pt"))

    if len(paths) != 5:
        raise RuntimeError("Expected 5 checkpoints")

    checkpoints = []

    for path in paths:
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=True
        )

        if checkpoint["classes"] != list(LABEL_MAP.keys()):
            raise ValueError(f"Unexpected class order: {path.name}")

        checkpoints.append((path, checkpoint))

    for path, checkpoint in checkpoints:
        old_classes = checkpoint["classes"]
        checkpoint["classes"] = CLASSES.copy()

        temp_path = path.with_suffix(".tmp")
        torch.save(checkpoint, temp_path)

        saved = torch.load(
            temp_path, map_location="cpu", weights_only=True
        )

        assert saved["classes"] == CLASSES
        assert saved["model_state"].keys() == checkpoint["model_state"].keys()

        for key in checkpoint["model_state"]:
            assert torch.equal(
                saved["model_state"][key],
                checkpoint["model_state"][key]
            ), f"Weight mismatch: {key}"

        temp_path.replace(path)

        print(f"\nMODEL: {path.name}")
        print(f"OLD: {old_classes}")
        print(f"NEW: {saved['classes']}")
        print("Weights unchanged: OK")

    print("\nAll 5 checkpoints converted successfully.")


if __name__ == "__main__":
    main()
