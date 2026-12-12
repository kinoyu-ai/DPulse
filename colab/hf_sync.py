"""Lightweight Private Hugging Face Hub Sync Helper for Colab TPU Runs.

Eliminates the need for Google Drive (`drive.mount`) by persisting prompts,
On-Policy data, cursors, resume_state.pt, checkpoints, and exports to a
private Hugging Face dataset repository over HTTPS.
"""

import os
import pathlib
import time
from typing import Iterable, Optional


def _get_api(token: Optional[str] = None):
    from huggingface_hub import HfApi

    tok = token or os.environ.get("HF_TOKEN") or None
    if not tok:
        return None
    return HfApi(token=tok)


def ensure_private_repo(repo_id: str, token: Optional[str] = None) -> bool:
    if not repo_id:
        return False
    api = _get_api(token)
    if api is None:
        print("[HF-Sync] Skipped (HF_TOKEN not set).", flush=True)
        return False
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    return True


def restore_workdir(repo_id: str, work_dir: str, token: Optional[str] = None) -> bool:
    """Download existing state from private HF repo into local work_dir on session start."""
    if not repo_id:
        return False
    tok = token or os.environ.get("HF_TOKEN") or None
    if not tok:
        print("[HF-Sync] Restore skipped (HF_TOKEN not set).", flush=True)
        return False
    from huggingface_hub import snapshot_download

    ensure_private_repo(repo_id, tok)
    t0 = time.time()
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=work_dir,
        token=tok,
    )
    print(f"[HF-Sync] Restored {repo_id} -> {work_dir} in {time.time() - t0:.1f}s", flush=True)
    return True


def sync_files(
    repo_id: str,
    base_dir: pathlib.Path,
    rel_paths: Iterable[str],
    commit_message: str,
    token: Optional[str] = None,
) -> bool:
    """Upload a list of files (relative to base_dir) in a single atomic HF commit."""
    if not repo_id:
        return False
    api = _get_api(token)
    if api is None:
        return False

    from huggingface_hub import CommitOperationAdd

    ops = []
    for rel in rel_paths:
        p = base_dir / rel
        if p.is_file():
            ops.append(
                CommitOperationAdd(
                    path_in_repo=rel.replace("\\", "/"),
                    path_or_fileobj=str(p),
                )
            )
    if not ops:
        return False

    for attempt in (1, 2):
        try:
            t0 = time.time()
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=ops,
                commit_message=commit_message,
            )
            print(
                f"[HF-Sync] Uploaded {len(ops)} file(s) to {repo_id} in {time.time() - t0:.1f}s ({commit_message})",
                flush=True,
            )
            return True
        except Exception as e:
            print(f"[HF-Sync] Upload attempt {attempt} failed: {e}", flush=True)
            if attempt == 1:
                time.sleep(5)
    return False
