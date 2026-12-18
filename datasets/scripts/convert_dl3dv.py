"""Convert DL3DV scenes to DatasetDL3DV chunks, including index.json."""

import argparse
import json
import re
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from tqdm import tqdm

IMAGE_SHAPES = {"images_8": (270, 480), "images_4": (540, 960)}

def scene_name(path):
    folder = path.parent
    return folder.parent.name if folder.name == "nerfstudio" else folder.name


def load_scene_names(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, (list, dict)) or any(not isinstance(key, str) for key in data):
        raise ValueError("test_scenes must be a JSON list of names or an index object")
    return {key.removeprefix("dl3dv_") for key in data}


def discover_scenes(root):
    if not root.is_dir():
        raise ValueError(f"input directory does not exist: {root}")
    scenes = {}
    for path in sorted(root.rglob("transforms.json")):
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        name = scene_name(path)
        if name in scenes:
            raise ValueError(f"duplicate scene {name}: {scenes[name]} and {path}")
        scenes[name] = path
    if not scenes:
        raise ValueError(f"no transforms.json files found under {root}")
    return scenes


def load_scene(metadata_path, img_subdir, key_prefix):
    import torch

    image_shape = IMAGE_SHAPES[img_subdir]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not metadata["frames"]:
        raise ValueError("scene has no frames")
    image_dir = metadata_path.parent / img_subdir
    images, timestamps, cameras = [], [], []
    blender_to_opencv = np.diag([1.0, -1.0, -1.0, 1.0])
    seen = set()
    for frame in metadata["frames"]:
        # Preserve metadata ordering: evaluation indices address this ordering.
        filename = PurePosixPath(frame["file_path"].replace("\\", "/")).name
        match = re.search(r"(\d+)$", Path(filename).stem)
        if match is None:
            raise ValueError(f"frame has no numeric timestamp: {filename}")
        timestamp = int(match.group(1))
        if timestamp in seen:
            raise ValueError(f"duplicate timestamp: {timestamp}")
        seen.add(timestamp)
        image_path = image_dir / filename
        with Image.open(image_path) as image:
            if image.mode != "RGB" or image.size != (image_shape[1], image_shape[0]):
                raise ValueError(f"{image_path}: expected RGB {image_shape[1]}x{image_shape[0]}, got {image.mode} {image.size}")
        raw = image_path.read_bytes()
        images.append(torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()))
        timestamps.append(timestamp)

        def value(name):
            return frame[name] if name in frame else metadata[name]

        width, height = float(value("w")), float(value("h"))
        if min(width, height) <= 0:
            raise ValueError("metadata image dimensions must be positive")
        intrinsics = [float(value("fl_x")) / width, float(value("fl_y")) / height,
                      float(value("cx")) / width, float(value("cy")) / height, 0.0, 0.0]
        c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
        if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
            raise ValueError(f"invalid camera matrix for {filename}")
        w2c = np.linalg.inv(c2w @ blender_to_opencv)
        camera = np.asarray(intrinsics + w2c[:3].reshape(-1).tolist(), dtype=np.float32)
        if not np.isfinite(camera).all():
            raise ValueError(f"non-finite camera parameters for {filename}")
        cameras.append(camera)
    name = scene_name(metadata_path)
    return {"key": key_prefix + name, "url": name,
            "timestamps": torch.tensor(timestamps, dtype=torch.int64),
            "cameras": torch.from_numpy(np.stack(cameras)), "images": images}


def convert(args):
    excluded = set()
    if args.stage == "train":
        test_index = args.test_scenes or args.output_dir / "test" / "index.json"
        if not test_index.is_file():
            raise ValueError(
                f"Benchmark index not found: {test_index}. Convert DL3DV Benchmark "
                "first, then use its test/index.json with --test_scenes."
            )
        excluded = load_scene_names(test_index)
        if not excluded:
            raise ValueError(f"Benchmark index contains no scenes: {test_index}")
        print(f"Excluding {len(excluded)} benchmark scenes from {test_index}")

    import torch

    scenes = discover_scenes(args.input_dir)
    selected = [(name, path) for name, path in scenes.items() if name not in excluded]
    if not selected:
        raise ValueError("no scenes remain after excluding the test split")
    output = args.output_dir / args.stage
    if output.exists() and (any(output.glob("*.torch")) or (output / "index.json").exists()):
        raise ValueError(f"{output} already contains chunks or an index; use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    index, errors, chunk = {}, {}, []
    chunk_bytes = chunk_number = 0
    target_bytes = int(args.chunk_mb * 1_000_000)

    def save_chunk():
        nonlocal chunk, chunk_bytes, chunk_number
        filename = f"{chunk_number:06d}.torch"
        temporary = output / (filename + ".partial")
        torch.save(chunk, temporary)
        temporary.replace(output / filename)
        for example in chunk:
            index[example["key"]] = filename
        index_path = output / "index.json.partial"
        index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
        index_path.replace(output / "index.json")
        chunk, chunk_bytes = [], 0
        chunk_number += 1

    for name, path in tqdm(selected, desc=f"Converting {args.stage}", unit="scene"):
        try:
            example = load_scene(path, args.img_subdir, args.key_prefix)
        except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
            if not args.skip_invalid:
                raise ValueError(f"scene {name}: {error}") from error
            errors[name] = str(error)
            tqdm.write(f"Skipping {name}: {error}")
            continue
        size = sum(image.numel() for image in example["images"])
        size += example["cameras"].numel() * 4 + example["timestamps"].numel() * 8
        if chunk and chunk_bytes + size > target_bytes:
            save_chunk()
        chunk.append(example)
        chunk_bytes += size
        if chunk_bytes >= target_bytes:
            save_chunk()
    if chunk:
        save_chunk()
    if errors:
        (output / "conversion_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    if not index:
        raise ValueError("no scenes were converted successfully")
    print(f"Saved {len(index)} scenes in {chunk_number} chunks to {output}")
    print(f"Excluded {len(scenes) - len(selected)} benchmark scenes; skipped {len(errors)} invalid scenes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True, help="Dataset root; stage is appended")
    parser.add_argument("--stage", choices=("train", "test"), required=True)
    parser.add_argument("--img_subdir", choices=tuple(IMAGE_SHAPES), default="images_8",
                        help="images_8: 270x480; images_4: 540x960 (height x width)")
    parser.add_argument("--test_scenes", type=Path, default=None,
                        help="Generated Benchmark index excluded from train (default: OUTPUT_DIR/test/index.json)")
    parser.add_argument("--key_prefix", default=None)
    parser.add_argument("--chunk_mb", type=float, default=200, help="Approximate chunk payload size in MB")
    parser.add_argument("--skip_invalid", action="store_true", help="Skip invalid scenes and write conversion_errors.json")
    args = parser.parse_args()
    if not np.isfinite(args.chunk_mb) or args.chunk_mb <= 0:
        parser.error("chunk_mb must be positive")
    if args.key_prefix is None:
        args.key_prefix = "dl3dv_" if args.stage == "train" else ""
    convert(args)


if __name__ == "__main__":
    main()
