""" This script is used to download the DL3DV-10 dataset for all resolution levels from the huggingface repo.
    As the whole dataset is too large for most users, we provide this script so that you can download the dataset efficiently based on your needs.
    We provide several options to download the dataset (image frames with poses):
        - [X] Resolution level: 4K, 2K, 960P, 480P  
        - [X] Subset of the 10K, e.g. 1K(0~1K), 2K(1K~2K), 3K(2K~3K), etc
        - [X] specific hash 
        - [X] file_type: raw video | images+poses | colmap cache 

    Notes:
        - file_type + resolution will decide which dataset repo to download the files 
        - subset will decide which subdir will be used 
        - if hash is set, only the specific hash will be downloaded

"""

import os

# Hide Hugging Face per-file bars, keeping the standalone overall tqdm bar.
# Set this before importing huggingface_hub.
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from os.path import join
import pandas as pd
from tqdm import tqdm
from huggingface_hub import hf_hub_download
import argparse
import time
import random
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import shutil
import urllib.request
import zipfile
from huggingface_hub import HfFileSystem

resolution2repo = {
    '480P': 'DL3DV/DL3DV-ALL-480P',
    '960P': 'DL3DV/DL3DV-ALL-960P',
    '2K': 'DL3DV/DL3DV-ALL-2K',
    '4K': 'DL3DV/DL3DV-ALL-4K'
}

def verify_access(repo: str):
    """ This function can be used to verify if the user has access to the repo. 

    :param repo: the repo name  
    :return: True if the user has access, False otherwise
    """    
    fs = HfFileSystem()
    try:
        fs.ls(f'datasets/{repo}')
        return True
    except Exception: 
        return False


def hf_download_path(repo: str, rel_path: str, odir: str, max_try: int = 5):
    """ hf api is not reliable, retry when failed with max tries

    :param repo: The huggingface dataset repo 
    :param rel_path: The relative path in the repo
    :param odir: output path 
    :param max_try: As the downloading is not a reliable process, we will retry for max_try times
    """	
    rel_path = rel_path.replace("\\", "/")
    for attempt in range(max_try):
        try:
            hf_hub_download(repo_id=repo, filename=rel_path,
                                      repo_type="dataset", local_dir=odir,
                                      cache_dir=join(odir, ".cache"))
            return True
        except Exception as error:
            if attempt + 1 == max_try:
                tqdm.write(f"ERROR: {repo}/{rel_path}: {error}")
                return False
            delay = min(2 ** attempt, 30) + random.uniform(0, 1)
            tqdm.write(f"Retry {attempt + 1}/{max_try}: {rel_path}: {error}; waiting {delay:.1f}s")
            time.sleep(delay)
    return False


def download_from_url(url: str, ofile: str):
    """ Download a file from the url to ofile 

    :param url: The url link 
    :param ofile: The output path 
    :return: True if download success, False otherwise
    """    
    try:
        # Use urllib.request.urlretrieve to download the file from `url` and save it locally at `local_file_path`
        urllib.request.urlretrieve(url, ofile)
        return True
    except Exception as e:
        print(f"An error occurred while downloading the file: {e}") 
        return False


def clean_huggingface_cache(output_dir: str, repo: str):
    """ Huggingface cache may take too much space, we clean the cache to save space if necessary

        Current huggingface hub does not provide good practice to clean the space.  
        We mannually clean the cache directory if necessary. 

    :param output_dir: the current output directory 
    :param output_dir: the huggingface repo 
    """    
    repo_cache_dir = repo.replace('/', '--')
    # cur_cache_dir = join(output_dir, '.cache', f'datasets--{repo_cache_dir}')
    cur_cache_dir = join(output_dir, '.cache')

    if os.path.exists(cur_cache_dir):
        shutil.rmtree(cur_cache_dir)
    

def get_download_list(subset_opt: str, hash_name: str, reso_opt: str, file_type: str, output_dir: str):
    """ Get the download list based on the subset and hash name

        1. Get the meta file   
        2. Select the subset. Based on reso_opt, get the downloading list prepared. 
        3. Return the download list.

    :param subset_opt: Subset of the 10K, e.g. 1K(0~1K), 2K(1K~2K), 3K(2K~3K), etc
    :param hash_name: If provided a non-empty string, ignore the subset_opt and only download the specific hash 
    :param reso_opt: The resolution to download. 
    :param file_type: The file type to download: video | images+poses | colmap_cache  
    :param output_dir: The output directory. 
    """    
    def to_download_item(hash_name, reso, batch, file_type):
        if file_type == 'images+poses':
            repo = resolution2repo[reso]
            rel_path = f'{batch}/{hash_name}.zip'
        elif file_type == 'video':
            repo = 'DL3DV/DL3DV-ALL-video'
            rel_path = f'{batch}/{hash_name}/video.mp4'
        elif file_type == 'colmap_cache':
            repo = 'DL3DV/DL3DV-ALL-ColmapCache'
            rel_path = f'{batch}/{hash_name}.zip'

        # return f'{repo}/{batch}/{hash_name}'
        return { 'repo': repo, 'rel_path': rel_path }

    ret = []

    meta_link = 'https://raw.githubusercontent.com/DL3DV-10K/Dataset/main/cache/DL3DV-valid.csv'
    cache_folder = join(output_dir, '.cache') 
    meta_file = join(cache_folder, 'DL3DV-valid.csv')
    os.makedirs(cache_folder, exist_ok=True)
    if not os.path.exists(meta_file):
        assert download_from_url(meta_link, meta_file), 'Download meta file failed.'

    df = pd.read_csv(meta_file)

    # if hash is set, ignore the subset_opt
    if hash_name != '':
        assert hash_name in df['hash'].values, f'Hash {hash_name} not found in the meta file.'

        batch = df[df['hash'] == hash_name]['batch'].values[0]
        link = to_download_item(hash_name, reso_opt, batch, file_type)
        ret = [link]
        return ret

    # if hash not set, we download the whole subset
    subdf = df[df['batch'] == subset_opt]
    if subdf.empty:
        raise ValueError(f'Subset {subset_opt} has no scenes in {meta_file}')
    for i, r in subdf.iterrows():
        hash_name = r['hash']
        ret.append(to_download_item(hash_name, reso_opt, subset_opt, file_type))

    return ret


def download(download_list: list, output_dir: str, is_clean_cache: bool,
             workers: int = 8, max_try: int = 5):
    """Download and extract scenes concurrently with at most 2 * workers queued.

    Cache cleanup happens only after all tasks succeed, so it cannot remove
    another worker's active download or failed-download resume data.
    """
    if workers < 1 or max_try < 1:
        raise ValueError("workers and max_try must be positive")
    # A duplicated archive must never be downloaded/extracted by two workers.
    items = list({(item["repo"], item["rel_path"].replace("\\", "/")):
                  {"repo": item["repo"], "rel_path": item["rel_path"].replace("\\", "/")}
                  for item in download_list}.values())

    def download_item(item):
        repo, rel_path = item["repo"], item["rel_path"]
        output_path = join(output_dir, rel_path)
        unpacked_path = output_path[:-4] if rel_path.endswith(".zip") else output_path
        # Preserve support for scenes previously extracted by the original script.
        # A leftover zip indicates an interrupted extraction: retry it, not skip it.
        if os.path.exists(unpacked_path) and not (
            rel_path.endswith(".zip") and os.path.exists(output_path)
        ):
            return True
        if not hf_download_path(repo, rel_path, output_dir, max_try):
            return False
        if rel_path.endswith(".zip"):
            with zipfile.ZipFile(output_path, "r") as archive:
                archive.extractall(join(output_dir, os.path.dirname(rel_path)))
            os.remove(output_path)
        return True

    succ_count = 0
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as executor, tqdm(
        total=len(items), desc="Downloading / extracting", unit="scene"
    ) as progress:
        pending = {}

        def submit_next():
            item = next(iterator, None)
            if item is None:
                return
            pending[executor.submit(download_item, item)] = item

        for _ in range(min(len(items), 2 * workers)):
            submit_next()
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                item = pending.pop(future)
                try:
                    success = future.result()
                except Exception as error:
                    tqdm.write(f"ERROR: {item['rel_path']}: {error}")
                    success = False
                succ_count += int(success)
                progress.update(1)
                submit_next()
    all_succeeded = succ_count == len(items)
    if is_clean_cache and all_succeeded and items:
        clean_huggingface_cache(output_dir, items[0]["repo"])
    print(f"Summary: {succ_count}/{len(items)} files downloaded successfully")
    return all_succeeded


def download_dataset(args):
    """ Download the dataset based on the user inputs.

    :param args: argparse args. Used to decide the subset.
    :return: download success or not
    """	
    output_dir = args.odir
    subset_opt = args.subset
    reso_opt   = args.resolution
    hash_name  = args.hash
    file_type  = args.file_type
    is_clean_cache = args.clean_cache

    os.makedirs(output_dir, exist_ok=True)

    download_list = get_download_list(subset_opt, hash_name, reso_opt, file_type, output_dir)
    return download(download_list, output_dir, is_clean_cache,
                    getattr(args, "workers", 8), getattr(args, "max_try", 5))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--odir', type=str, help='output directory', required=True)
    parser.add_argument('--subset', choices=['1K', '2K', '3K', '4K', '5K', '6K', '7K', '8K', '9K', '10K', '11K'], help='The subset of the benchmark to download', required=True)
    parser.add_argument('--resolution', choices=['4K', '2K', '960P', '480P'], help='The resolution to donwnload', required=True)
    parser.add_argument('--file_type', choices=['images+poses', 'video', 'colmap_cache'], help='The file type to download', required=True, default='images+poses')
    parser.add_argument('--hash', type=str, help='If set subset=hash, this is the hash code of the scene to download', default='')
    parser.add_argument('--clean_cache', action='store_true', help='If set, will clean the huggingface cache to save space')
    parser.add_argument('--workers', type=int, default=8,
                        help='Concurrent scene downloads / extractions (default: 8).')
    parser.add_argument('--max_try', type=int, default=5,
                        help='Maximum download attempts per file (default: 5).')
    params = parser.parse_args()
    if params.workers < 1 or params.max_try < 1:
        parser.error('--workers and --max_try must be positive')

    assert params.file_type in ['images+poses', 'video', 'colmap_cache'], 'Check the file_type input.'

    if params.file_type == 'images+poses':
        repo = resolution2repo[params.resolution]
    elif params.file_type == 'video':
        repo = 'DL3DV/DL3DV-ALL-video'
    elif params.file_type == 'colmap_cache':
        repo = 'DL3DV/DL3DV-ALL-ColmapCache'

    if not verify_access(repo):
        print(f'You have not grant the access yet. Go to relevant huggingface repo (https://huggingface.co/datasets/{repo}) and apply for the access.')
        exit(1)

    if download_dataset(params):
        print('Download Done. Refer to', params.odir)
    else:
        print(f'Download to {params.odir} failed. See error messsage.')
        raise SystemExit(1)
