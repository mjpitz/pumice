"""Remote-offload backends for CheckpointManager.

Each backend implements the `(local_dir: Path, step: int) -> None` signature
that `CheckpointManager.remote_sync` expects. `sync_from_uri(uri)` builds the
appropriate backend from a URI, so `pumice train --remote s3://bucket/prefix`
or `--remote hf://user/repo` wires remote offload automatically.
"""

import subprocess
from pathlib import Path
from urllib.parse import urlparse


class S3Sync:
    """Shells out to the AWS CLI. Requires `aws` in PATH and credentials in the
    standard AWS locations (env vars, ~/.aws, instance role)."""

    def __init__(self, bucket: str, prefix: str = "") -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")

    def __call__(self, local_dir: Path, step: int) -> None:
        dest = f"s3://{self.bucket}/{self.prefix}/{local_dir.name}/" if self.prefix else (
            f"s3://{self.bucket}/{local_dir.name}/"
        )
        subprocess.run(["aws", "s3", "sync", str(local_dir), dest], check=True)


class HfHubSync:
    """Uploads via huggingface_hub (already installed as a transitive dep of
    `datasets`). Requires HF_TOKEN (or hf CLI login) for write access."""

    def __init__(self, repo_id: str, repo_type: str = "model") -> None:
        self.repo_id = repo_id
        self.repo_type = repo_type

    def __call__(self, local_dir: Path, step: int) -> None:
        from huggingface_hub import HfApi

        HfApi().upload_folder(
            folder_path=str(local_dir),
            path_in_repo=local_dir.name,
            repo_id=self.repo_id,
            repo_type=self.repo_type,
        )


def sync_from_uri(uri: str):
    """Return a sync callable for the given URI, or None if `uri` is empty/None.

    Supported schemes:
      - s3://bucket[/prefix]
      - hf://user/repo
    """
    if not uri:
        return None
    parsed = urlparse(uri)
    scheme = parsed.scheme.lower()
    if scheme == "s3":
        if not parsed.netloc:
            raise ValueError(f"s3 URI {uri!r} missing bucket")
        prefix = parsed.path.lstrip("/")
        return S3Sync(bucket=parsed.netloc, prefix=prefix)
    if scheme == "hf":
        # hf://user/repo → repo_id = "user/repo"
        repo_id = f"{parsed.netloc}{parsed.path}".strip("/")
        if "/" not in repo_id:
            raise ValueError(f"hf URI {uri!r} must look like hf://user/repo")
        return HfHubSync(repo_id=repo_id)
    raise ValueError(f"unknown remote scheme {scheme!r}; expected s3 or hf")
