"""Archive completed paper experiments, verify every byte, then remove sources.

Only the explicitly listed completed simulation directories and duplicate PNG
sequences are eligible. Paper panels, tables, manifests, and model files stay put.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import zipfile


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/data'
DEST = ROOT / 'data/archives/2026-11-30'


def digest_stream(stream):
    value = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        value.update(chunk)
    return value.hexdigest()


def digest(path):
    with path.open('rb') as stream:
        return digest_stream(stream)


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def inventory(roots):
    files = {}
    for root in roots:
        assert root.parent == DATA and root.is_dir() and not root.is_symlink(), root
        for path in sorted(root.rglob('*')):
            if path.is_symlink():
                raise RuntimeError(f'Refusing to follow symlink: {path}')
            if path.is_dir():
                continue
            if not path.is_file():
                raise RuntimeError(f'Unsupported entry: {path}')
            before = path.stat()
            checksum = digest(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f'Source changed while hashing: {path}')
            files[path.relative_to(DATA).as_posix()] = dict(
                size=after.st_size, allocated_bytes=after.st_blocks * 512,
                mtime_ns=after.st_mtime_ns, sha256=checksum)
    return files


def unchanged(roots, files):
    observed = {p.relative_to(DATA).as_posix()
                for root in roots for p in root.rglob('*') if not p.is_dir()}
    if observed != set(files):
        raise RuntimeError('Source file set changed; refusing removal')
    for relative, record in files.items():
        path = DATA / relative
        stat = path.stat()
        if path.is_symlink() or stat.st_size != record['size'] or digest(path) != record['sha256']:
            raise RuntimeError(f'Source changed; refusing removal: {path}')


def verify_tar(archive, files):
    seen = set()
    process = subprocess.Popen(['zstd', '-q', '-d', '-c', str(archive)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=process.stdout, mode='r|') as tar:
            for member in tar:
                if member.isdir():
                    continue
                if not member.isfile() or member.name not in files or member.name in seen:
                    raise RuntimeError(f'Unexpected archive member: {member.name}')
                record = files[member.name]
                with tar.extractfile(member) as stream:
                    if member.size != record['size'] or digest_stream(stream) != record['sha256']:
                        raise RuntimeError(f'Archive verification failed: {member.name}')
                seen.add(member.name)
        # Drain the frame footer too, so zstd verifies its complete stream.
        if process.stdout.read().strip(b'\0'):
            raise RuntimeError('Unexpected data after tar stream')
        if process.wait() or seen != set(files):
            raise RuntimeError('Incomplete archive')
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        process.stdout.close()


def archive_group(name, roots, index):
    roots = sorted(roots)
    if not roots:
        return
    archive = DEST / f'{name}.tar.zst'
    partial = archive.with_suffix(archive.suffix + '.partial')
    manifest_path = DEST / f'{name}.files.json'
    if archive.exists() or partial.exists() or manifest_path.exists():
        raise RuntimeError(f'Archive destination already exists: {archive}')
    print(f'{name}: hashing {len(roots)} source folders', flush=True)
    files = inventory(roots)
    logical = sum(f['size'] for f in files.values())
    allocated = sum(f['allocated_bytes'] for f in files.values())
    if shutil.disk_usage(DEST).free < logical + 200_000_000:
        raise RuntimeError(f'Insufficient temporary archive space for {name}')
    save(manifest_path, dict(source_base='data/data', roots=[r.name for r in roots], files=files))
    print(f'{name}: compressing {len(files)} files ({logical / 1e6:.1f} MB)', flush=True)
    process = subprocess.Popen(['zstd', '-q', '-T2', '-10', '-o', str(partial)], stdin=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=process.stdin, mode='w|', format=tarfile.PAX_FORMAT) as tar:
            for root in roots:
                tar.add(root, arcname=root.name)
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Compression failed')
    except BaseException:
        process.kill()
        process.wait()
        raise
    print(f'{name}: verifying archived content against every source SHA-256', flush=True)
    verify_tar(partial, files)
    unchanged(roots, files)
    partial.replace(archive)
    record = dict(kind='tar.zst', archive=str(archive.relative_to(ROOT)),
        archive_sha256=digest(archive), manifest=str(manifest_path.relative_to(ROOT)),
        source_roots=[str(r.relative_to(ROOT)) for r in roots], source_files=len(files),
        source_logical_bytes=logical, source_allocated_file_bytes=allocated,
        archive_bytes=archive.stat().st_size, status='verified_pending_removal')
    index['archives'].append(record)
    save(DEST / 'archive_index.json', index)
    for root in roots:
        shutil.rmtree(root)
    record['status'] = 'verified_sources_removed'
    save(DEST / 'archive_index.json', index)
    print(f'{name}: saved {archive.stat().st_size / 1e6:.1f} MB archive; sources removed', flush=True)


def remove_duplicate_frames(relative, archive_name, index):
    base = DATA / relative
    frames = base / 'frames'
    archive = base / archive_name
    if not frames.is_dir() or not archive.is_file():
        return
    files = {}
    print(f'{relative}: verifying expanded frames against existing ZIP', flush=True)
    with zipfile.ZipFile(archive) as z:
        for path in sorted(frames.rglob('*')):
            if path.is_symlink():
                raise RuntimeError(f'Unexpected frame symlink: {path}')
            if path.is_dir():
                continue
            member = path.relative_to(base).as_posix()
            try:
                info = z.getinfo(member)
            except KeyError:
                print(f'{relative}: leaving frames in place; ZIP lacks {member}', flush=True)
                return
            checksum = digest(path)
            with z.open(info) as stream:
                if info.file_size != path.stat().st_size or digest_stream(stream) != checksum:
                    print(f'{relative}: leaving frames in place; ZIP differs at {member}', flush=True)
                    return
            files[path.relative_to(DATA).as_posix()] = dict(
                size=path.stat().st_size, sha256=checksum)
    unchanged([frames], files)
    record = dict(kind='existing_zip', archive=str(archive.relative_to(ROOT)),
        archive_sha256=digest(archive), source_root=str(frames.relative_to(ROOT)),
        source_files=len(files), source_logical_bytes=sum(f['size'] for f in files.values()),
        member_prefix='frames/', status='verified_pending_removal', files=files)
    index['archives'].append(record)
    save(DEST / 'archive_index.json', index)
    shutil.rmtree(frames)
    record['status'] = 'verified_sources_removed'
    save(DEST / 'archive_index.json', index)
    print(f'{relative}: removed {len(files)} duplicate expanded frames; ZIP retained', flush=True)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    if (DEST / 'archive_index.json').exists():
        raise RuntimeError('Archive run already exists; inspect its index before continuing')
    index = dict(created_unix=time.time(), authorized_scope='Completed experimental data and verified duplicate image sequences',
        free_bytes_before=shutil.disk_usage(ROOT).free, archives=[])
    with (DATA / 'paper_mc_tracking_full_v2/runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads((DATA / 'paper_mc_tracking_full_v2/progress.json').read_text())
        assert state['state'] == 'stopped_user' and state['completed_runs'] == 866
        mc_roots = [DATA / r['run'] for r in state['records']]
        assert len(mc_roots) == len(set(mc_roots)) == 866
        archive_group('monte_carlo_trials', mc_roots, index)
        for name in ('obstacle_log_moving_alpha600_R075_20261126',
                     'walking_si_star_comparison_20261125',
                     'maze_async_continue_20261127', 'running_restored_validation'):
            archive_group(name, [DATA / name], index)
        for relative, name in (
                ('paper_r1/final', 'r1_png_sequences.zip'),
                ('paper_r2/draft', 'r2_png_sequences.zip'),
                ('paper_r3/draft', 'r3_png_sequences.zip'),
                ('paper_r4/draft', 'r4_png_sequences.zip')):
            remove_duplicate_frames(relative, name, index)
        state['data_storage'] = dict(state='archived',
            index=str((DEST / 'archive_index.json').relative_to(ROOT)),
            resume_requires_restoring_trial_archive=True,
            final_tables_and_figures='data/data/paper_mc_tracking_full_v2/stage1/final')
        save(DATA / 'paper_mc_tracking_full_v2/progress.json', state)
    index['free_bytes_after'] = shutil.disk_usage(ROOT).free
    index['net_bytes_freed'] = index['free_bytes_after'] - index['free_bytes_before']
    index['state'] = 'complete'
    save(DEST / 'archive_index.json', index)
    print(json.dumps({k: v for k, v in index.items() if k != 'archives'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
