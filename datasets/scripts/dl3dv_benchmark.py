""" This script is used to download the DL3DV benchmark from the huggingface repo.

    The benchmark is composed of 140 different scenes covering different scene complexities (reflection, transparency, indoor/outdoor, etc.) 

    The whole benchmark is very large: 2.1 TB. So we provide this script to download the subset of the dataset based on common needs. 

    NOTE: The script is modified, now it only download the `transforms.json` and `images_*` files under the `nerfstudio` directory for each scene.

    Downloads run concurrently across scenes with a bounded worker pool.
"""

import os

# Suppress Hugging Face per-file bars; keep our standalone tqdm total progress.
# Must be set before importing huggingface_hub.
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from os.path import join
import pandas as pd
from tqdm import tqdm
from huggingface_hub import hf_hub_download
import argparse
import time
import random
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path, PurePosixPath
import pickle
import shutil

repo_root = 'DL3DV/DL3DV-10K-Benchmark'
SPECIAL_HASH = '07d9f9724ca854fae07cb4c57d7ea22bf667d5decd4058f547728922f909956b'


def repo_relative_path(repo_path):
    normalized = str(repo_path).replace("\\", "/")
    prefix = repo_root + "/"
    return normalized[len(prefix):] if normalized.startswith(prefix) else normalized


def download_task(path):
    """A task is (remote source, local destination); ordinary files use one path."""
    source, destination = path if isinstance(path, tuple) else (path, path)
    return repo_relative_path(source), repo_relative_path(destination)


def hf_download_path(repo_path, odir: str, max_try: int = 5):
    """Download directly using HF cache handling, without local validation."""
    source, destination = download_task(repo_path)
    # Remapped sources live separately so copying cannot overwrite another source.
    download_dir = (join(odir, ".cache", "level-remap-sources")
                    if source != destination else odir)
    rel_path = source
    for attempt in range(max_try):
        try:
            hf_hub_download(
                repo_id=repo_root, filename=rel_path, repo_type="dataset",
                local_dir=download_dir, cache_dir=join(odir, ".cache"),
            )
            if source != destination:
                source_file = Path(download_dir).joinpath(*PurePosixPath(source).parts)
                target = Path(odir).joinpath(*PurePosixPath(destination).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + ".remap-partial")
                try:
                    shutil.copyfile(source_file, temporary)
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
            return True
        except Exception as error:
            if attempt + 1 == max_try:
                tqdm.write(f"ERROR: {rel_path}: {error}")
                return False
            delay = min(2 ** attempt, 30) + random.uniform(0, 1)
            tqdm.write(f"Retry {attempt + 1}/{max_try}: {rel_path}: {error}; waiting {delay:.1f}s")
            time.sleep(delay)
    return False


def files_for_hash(filepath_dict, scene_hash, only_level=None):
    """Select files, remapping this exceptional scene's source level to level/2.

    With --only_level 2 the source is images_1 (or images if level 1 has no suffix).
    With no level filter, remap every images_2/4/8 folder present in the file list.
    """
    files = [str(path).replace("\\", "/") for path in filepath_dict[scene_hash]]
    if scene_hash != SPECIAL_HASH:
        if only_level is None:
            return files
        return [path for path in files
                if "nerfstudio" in PurePosixPath(path).parts
                and (f"images_{only_level}" in PurePosixPath(path).parts
                     or PurePosixPath(path).name == "transforms.json")]

    parts_by_file = [(path, PurePosixPath(path).parts) for path in files]
    available_folders = {part for _, parts in parts_by_file if "nerfstudio" in parts
                         for part in parts if part == "images" or part.startswith("images_")}
    levels = [only_level] if only_level is not None else [
        level for level in (2, 4, 8) if f"images_{level}" in available_folders]
    selected = [path for path, parts in parts_by_file
                if (only_level is None and not any(part in available_folders for part in parts))
                or ("nerfstudio" in parts and PurePosixPath(path).name == "transforms.json")]
    for level in levels:
        source_folder = f"images_{level // 2}"
        if level == 2 and source_folder not in available_folders and "images" in available_folders:
            source_folder = "images"
        source_files = [(path, parts) for path, parts in parts_by_file
                        if "nerfstudio" in parts and source_folder in parts]
        if not source_files:
            raise ValueError(f"{scene_hash}: source {source_folder} missing for requested images_{level}")
        tqdm.write(f"Special scene {scene_hash}: {source_folder} -> images_{level}")
        for path, parts in source_files:
            destination_parts = tuple(f"images_{level}" if part == source_folder else part for part in parts)
            selected.append((path, str(PurePosixPath(*destination_parts))))
    return selected


def download_files_parallel(paths, odir, workers=8, max_try=5):
    """Use one pool for all scenes; bound outstanding tasks to 2 * workers."""
    if workers < 1 or max_try < 1:
        raise ValueError("workers and max_try must be positive")
    paths = list(dict.fromkeys(download_task(path) for path in paths))
    if not paths:
        return True
    iterator = iter(paths)
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as executor, tqdm(
        total=len(paths), desc="Downloading files", unit="file"
    ) as progress:
        pending = {}

        def submit_next():
            path = next(iterator, None)
            if path is None:
                return False
            pending[executor.submit(hf_download_path, path, odir, max_try)] = path
            return True

        for _ in range(min(len(paths), 2 * workers)):
            submit_next()
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                path = pending.pop(future)
                if not future.result():
                    failed.append(path)
                progress.update(1)
                submit_next()
    if failed:
        tqdm.write(f"Failed to download {len(failed)} files; rerun to retry using the existing cache.")
    return not failed


def download_by_hash(filepath_dict, odir, hash, only_level=None, workers=8, max_try=5):
    """Compatibility entry point for downloading a single scene."""
    return download_files_parallel(files_for_hash(filepath_dict, hash, only_level),
                                   odir, workers, max_try)


def download_benchmark(args):
    """ Download the benchmark based on the user inputs.

        1. download the benchmark-meta.csv
        2. based on the args, download the specific subset 
            a. full benchmark 
            b. full benchmark in images_4 resolution level 
            c. full benchmark only with nerfstudio colmaps (w.o. gaussian splatting colmaps) 
            d. specific scene based on the index in [0, 140)

    :param args: argparse args. Used to decide the subset.
    :return: download success or not
    """	
    output_dir = args.odir
    subset_opt = args.subset
    level_opt = args.only_level
    hash_name  = args.hash
    is_clean_cache = args.clean_cache

    os.makedirs(output_dir, exist_ok=True)

    # STEP 1: download the benchmark-meta.csv and .cache/filelist.bin
    meta_repo_path = join(repo_root, 'benchmark-meta.csv')
    cache_file_path = join(repo_root, '.cache/filelist.bin')
    if hf_download_path(meta_repo_path, output_dir, getattr(args, "max_try", 5)) == False:
        print('ERROR: Download benchmark-meta.csv failed.')
        return False

    if hf_download_path(cache_file_path, output_dir, getattr(args, "max_try", 5)) == False:
        print('ERROR: Download .cache/filelist.bin failed.')
        return False


    # STEP 2: download the specific subset
    df = pd.read_csv(join(output_dir, 'benchmark-meta.csv'))
    with open(join(output_dir, '.cache/filelist.bin'), 'rb') as cache_file:
        filepath_dict = pickle.load(cache_file)
    hashlist = df['hash'].tolist()
    download_list = hashlist

    # sanity check 
    if subset_opt == 'hash':  
        if hash_name not in hashlist: 
            print(f'ERROR: hash {hash_name} not in the benchmark-meta.csv')
            return False

        # if subset is hash, only download the specific hash
        download_list = [hash_name]

    
    # One shared pool avoids multiplying concurrency by the number of scenes.
    download_paths = [path for scene_hash in download_list
                      for path in files_for_hash(filepath_dict, scene_hash, level_opt)]
    workers = getattr(args, "workers", 8)
    max_try = getattr(args, "max_try", 5)
    print(f"Selected {len(download_list)} scenes, {len(set(download_paths))} files; workers={workers}")
    if not download_files_parallel(download_paths, output_dir, workers, max_try):
        return False

    if is_clean_cache:
        shutil.rmtree(join(output_dir, '.cache'))

    return True 


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--odir', type=str, help='output directory', default='DL3DV-10K-Benchmark')
    parser.add_argument('--subset', choices=['full', 'hash'], help='The subset of the benchmark to download', required=True)
    parser.add_argument('--only_level', type=int, choices=[2, 4, 8], help='If set, only the specific resolution level will be downloaded to save space.')
    parser.add_argument('--clean_cache', action='store_true', help='If set, will clean the huggingface cache to save space')
    parser.add_argument('--hash', type=str, help='If set subset=hash, this is the hash code of the scene to download', default='')
    parser.add_argument('--workers', type=int, default=8,
                        help='Concurrent file downloads across all scenes (default: 8).')
    parser.add_argument('--max_try', type=int, default=5,
                        help='Maximum attempts per file (default: 5).')
    params = parser.parse_args()
    if params.workers < 1 or params.max_try < 1:
        parser.error('--workers and --max_try must be positive')


    if download_benchmark(params):
        print('Download Done. Refer to', params.odir)
    else:
        print(f'Download to {params.odir} Failed. See error messsage.')
        raise SystemExit(1)
