from pathlib import Path
from unittest.mock import patch

import pytest

from pumice.sync import HfHubSync, S3Sync, sync_from_uri


def test_sync_from_uri_none_returns_none():
    assert sync_from_uri(None) is None
    assert sync_from_uri("") is None


def test_sync_from_uri_s3():
    s = sync_from_uri("s3://my-bucket/pumice/checkpoints")
    assert isinstance(s, S3Sync)
    assert s.bucket == "my-bucket"
    assert s.prefix == "pumice/checkpoints"


def test_sync_from_uri_s3_no_prefix():
    s = sync_from_uri("s3://my-bucket")
    assert isinstance(s, S3Sync)
    assert s.bucket == "my-bucket"
    assert s.prefix == ""


def test_sync_from_uri_hf():
    s = sync_from_uri("hf://mjpitz/pumice-checkpoints")
    assert isinstance(s, HfHubSync)
    assert s.repo_id == "mjpitz/pumice-checkpoints"


def test_sync_from_uri_rejects_malformed():
    with pytest.raises(ValueError, match="unknown remote scheme"):
        sync_from_uri("ftp://bucket/x")
    with pytest.raises(ValueError, match="missing bucket"):
        sync_from_uri("s3:///only-a-key")
    with pytest.raises(ValueError, match="user/repo"):
        sync_from_uri("hf://just-a-user")


def test_s3_sync_shells_out_to_aws_cli(tmp_path):
    s = S3Sync(bucket="b", prefix="pre")
    with patch("subprocess.run") as run:
        s(tmp_path / "step_0000000500", 500)
    run.assert_called_once()
    args = run.call_args[0][0]
    assert args[0] == "aws"
    assert args[1:3] == ["s3", "sync"]
    assert args[3].endswith("step_0000000500")
    assert args[4] == "s3://b/pre/step_0000000500/"


def test_s3_sync_without_prefix_still_builds_valid_uri(tmp_path):
    s = S3Sync(bucket="b")
    with patch("subprocess.run") as run:
        s(Path("/tmp/step_0000000001"), 1)
    args = run.call_args[0][0]
    assert args[4] == "s3://b/step_0000000001/"
