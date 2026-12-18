"""Rebuild an index for existing DL3DV tensor chunks."""

import argparse
import json
from pathlib import Path

from tqdm import tqdm


def generate_index(dataset_path, stage):
    import torch

    folder = dataset_path / stage
    chunks = sorted(folder.glob("*.torch"))
    if not chunks:
        raise ValueError(f"no .torch chunks found in {folder}")
    index = {}
    for path in tqdm(chunks, desc=f"Indexing {stage}"):
        for example in torch.load(path, map_location="cpu", weights_only=True):
            key = example["key"]
            if key in index:
                raise ValueError(f"duplicate scene key {key} in {path}")
            index[key] = path.name
    temporary = folder / "index.json.partial"
    temporary.write_text(json.dumps(index, indent=2), encoding="utf-8")
    temporary.replace(folder / "index.json")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--stage", choices=("train", "test"), required=True)
    args = parser.parse_args()
    generate_index(args.dataset_path, args.stage)
