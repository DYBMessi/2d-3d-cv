"""Resume public model weight downloads across verified HTTP byte ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener

from huggingface_hub import HfApi, snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('repo')
    parser.add_argument('--revision')
    parser.add_argument('--file', action='append', help='Weight file name. Defaults to all safetensors.')
    parser.add_argument('--hf-only', action='store_true', help='Fetch ranges only from Hugging Face.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--use-hf-proxy', action='store_true')
    args = parser.parse_args()
    lock_folder = Path(os.environ['HF_HOME']) / '.project-download-locks'
    lock_folder.mkdir(parents=True, exist_ok=True)
    lock_file = (lock_folder / args.repo.replace('/', '--')).open('w')
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
    started = perf_counter()
    api = HfApi()
    repo_cache = Path(os.environ['HF_HOME']) / 'hub' / f'models--{args.repo.replace("/", "--")}'
    ref = repo_cache / 'refs/main'
    revision = args.revision or (ref.read_text().strip() if ref.is_file() else api.model_info(args.repo).sha)
    tree = list(api.list_repo_tree(args.repo, revision=revision))
    weights = [entry for entry in tree if entry.lfs and
               (entry.path in args.file if args.file else entry.path.endswith('.safetensors'))]
    if not weights:
        raise RuntimeError(f'No requested weight files listed for {args.repo}')

    mirror_api = f'https://modelscope.cn/api/v1/models/{args.repo}/repo/files?Revision=master&Recursive=true'
    if not args.hf_only:
        opener = build_opener(ProxyHandler({}))
        with opener.open(mirror_api, timeout=40) as response:
            mirror = {entry['Path']: entry for entry in json.load(response)['Data']['Files']}
        for entry in weights:
            candidate = mirror[entry.path]
            if entry.size != candidate['Size'] or entry.lfs.sha256 != candidate['Sha256']:
                raise RuntimeError(f'Official SHA-256 mismatch for {args.repo}/{entry.path}')
    print(f'{args.repo} {revision}: expected SHA-256 metadata for {len(weights)} files, '
          f'{sum(item.size for item in weights)} bytes', flush=True)

    snapshot = Path(snapshot_download(
        args.repo, revision=revision, allow_patterns=['*.json', '*.jinja', '*.txt', '*.tiktoken', '*.py', '*.model', '*.yaml'],
    ))
    blobs = snapshot.parents[1] / 'blobs'
    plans = []
    chunks = []
    resumed = 0
    chunk_size = 16 * 1024**2
    for entry in weights:
        target = blobs / entry.lfs.sha256
        partial = target.with_suffix('.modelscope-part')
        pieces = []
        if not target.exists():
            offset = partial.stat().st_size if partial.exists() else 0
            filename = quote(entry.path)
            mirror_url = f'https://modelscope.cn/models/{args.repo}/resolve/master/{filename}'
            official_url = f'https://huggingface.co/{args.repo}/resolve/{revision}/{filename}?download=true'
            for start in range(offset, entry.size, chunk_size):
                stop = min(start + chunk_size, entry.size)
                piece = partial.with_suffix(f'.{start}-{stop}.part')
                pieces.append(piece)
                if piece.is_file() and piece.stat().st_size == stop - start:
                    resumed += 1
                else:
                    chunks.append((mirror_url, official_url, start, stop, piece))
        plans.append((entry, target, partial, pieces))

    def fetch_chunk(chunk):
        mirror_url, official_url, start, stop, piece = chunk
        incoming = piece.with_suffix('.incoming')
        headers = piece.with_suffix('.headers')
        for attempt in range(20):
            have = piece.stat().st_size if piece.exists() else 0
            remaining = stop - start - have
            if remaining == 0:
                return
            incoming.unlink(missing_ok=True)
            direct = not args.hf_only and (not args.use_hf_proxy or (start // chunk_size + attempt) % 3 == 0)
            url = mirror_url if direct else official_url
            response = subprocess.run([
                'curl', '-4', *(['--noproxy', '*'] if direct else []), '--fail', '--silent', '--show-error', '--location',
                '--connect-timeout', '8', '--max-time', '28', '--max-filesize', str(remaining),
                '--range', f'{start + have}-{stop-1}', '--write-out', '%{http_code}',
                '--dump-header', str(headers), '--output', str(incoming), url,
            ], capture_output=True, text=True)
            header_text = headers.read_text(errors='replace').lower() if headers.exists() else ''
            headers.unlink(missing_ok=True)
            expected_range = f'content-range: bytes {start + have}-{stop-1}/'
            if response.stdout == '206' and expected_range in header_text and incoming.exists() and 0 < incoming.stat().st_size <= remaining:
                with piece.open('ab') as output, incoming.open('rb') as data:
                    shutil.copyfileobj(data, output)
                if piece.stat().st_size == stop - start:
                    incoming.unlink()
                    return
        raise RuntimeError(f'Failed range {start}-{stop-1} of {url}, curl status {response.returncode}')

    print(f'{args.repo}: resuming {resumed} complete ranges, fetching {len(chunks)} remaining ranges with {args.workers} workers', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        downloads = [executor.submit(fetch_chunk, chunk) for chunk in chunks]
        for index, download in enumerate(as_completed(downloads), 1):
            download.result()
            if index % 24 == 0 or index == len(chunks):
                print(f'{args.repo}: finished {resumed + index}/{resumed + len(chunks)} ranges', flush=True)

    for entry, target, partial, pieces in plans:
        if not target.exists():
            assembled = target.with_suffix('.assembled')
            with assembled.open('wb') as target_file:
                if partial.exists():
                    with partial.open('rb') as source:
                        shutil.copyfileobj(source, target_file)
                for piece in pieces:
                    with piece.open('rb') as source:
                        shutil.copyfileobj(source, target_file)
            with assembled.open('rb') as data:
                fingerprint = file_digest(data, 'sha256').hexdigest()
            if assembled.stat().st_size != entry.size or fingerprint != entry.lfs.sha256:
                raise RuntimeError(f'Incomplete or corrupted model file {entry.path}')
            os.replace(assembled, target)
            partial.unlink(missing_ok=True)
            for piece in pieces:
                piece.unlink(missing_ok=True)
        link = snapshot / entry.path
        if not link.exists():
            link.symlink_to(os.path.relpath(target, link.parent))
        print(f'{args.repo}/{entry.path} verified', flush=True)
    print(f'{args.repo} verified in {perf_counter() - started:.2f} s', flush=True)
    print(snapshot, flush=True)


if __name__ == '__main__':
    main()
