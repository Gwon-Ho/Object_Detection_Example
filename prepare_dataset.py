"""Rebuild the original split from local X-AnyLabeling rectangles."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

DATA = Path(__file__).resolve().parent / "dataset"
NAMES = yaml.safe_load((DATA / "data.yaml").read_text(encoding="utf8"))["names"]


def convert(image):
    annotation = json.loads(image.with_suffix(".json").read_text(encoding="utf-8-sig"))
    with Image.open(image) as im:
        size = np.array(im.size)
    lines = []
    for shape in annotation["shapes"]:
        if shape["shape_type"] != "rectangle":
            raise ValueError(image)
        k = NAMES.index(shape["label"])
        points = np.asarray(shape["points"], dtype=float)
        clipped = np.clip(points, 0, size)
        if not np.isfinite(points).all() or np.abs(clipped - points).max() >= 1:
            raise ValueError(image)
        x1, y1 = clipped.min(0) / size
        x2, y2 = clipped.max(0) / size
        if x1 >= x2 or y1 >= y2:
            raise ValueError(image)
        lines.append(f"{k} {(x1+x2)/2:.10f} {(y1+y2)/2:.10f} {x2-x1:.10f} {y2-y1:.10f}")
    if not lines or len(lines) != len(set(lines)):
        raise ValueError(image)
    return "\n".join(lines) + "\n"


def prepare(source):
    jobs = []
    with (DATA / "split.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            split, name = row["split"], row["image"]
            if split == "excluded_empty":
                continue
            if split not in ("train", "val", "test") or Path(name).name != name:
                raise ValueError(row)
            image = source / name
            target = DATA / "images" / split / name
            label = DATA / "labels" / split / (image.stem + ".txt")
            if target.exists() or label.exists():
                raise FileExistsError(name)
            jobs.append((image, target, label, convert(image)))
    for image, target, label, text in jobs:
        target.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, target)
        label.write_text(text, encoding="ascii")
    print(f"Prepared {len(jobs)} images.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Directory with matching JPG and JSON files")
    prepare(parser.parse_args().source)
