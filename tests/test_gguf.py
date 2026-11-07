from unittest.mock import patch

import pytest

from pumice.gguf import _find_quantize_binary, _resolve_llamacpp, convert, quantize


def _fake_llamacpp(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "convert_hf_to_gguf.py").write_text("# stub\n")
    bin_dir = root / "build" / "bin"
    bin_dir.mkdir(parents=True)
    quantize_bin = bin_dir / "llama-quantize"
    quantize_bin.write_text("#!/bin/sh\necho stub\n")
    quantize_bin.chmod(0o755)
    return root


def test_resolve_llamacpp_requires_pointer(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMACPP_HOME", raising=False)
    with pytest.raises(RuntimeError, match="llama.cpp location unknown"):
        _resolve_llamacpp(None)


def test_resolve_llamacpp_uses_env_var(tmp_path, monkeypatch):
    _fake_llamacpp(tmp_path / "lc")
    monkeypatch.setenv("LLAMACPP_HOME", str(tmp_path / "lc"))
    root = _resolve_llamacpp(None)
    assert root == (tmp_path / "lc").resolve()


def test_resolve_llamacpp_missing_converter_raises(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(RuntimeError, match="convert_hf_to_gguf.py not found"):
        _resolve_llamacpp(tmp_path / "empty")


def test_find_quantize_binary_prefers_build_bin(tmp_path):
    root = _fake_llamacpp(tmp_path / "lc")
    binary = _find_quantize_binary(root)
    assert binary == root / "build" / "bin" / "llama-quantize"


def test_convert_invokes_converter_with_expected_args(tmp_path):
    root = _fake_llamacpp(tmp_path / "lc")
    input_dir = tmp_path / "pretrained"
    input_dir.mkdir()
    output = tmp_path / "model.gguf"

    with patch("subprocess.run") as run:
        convert(input_dir, output, outtype="bf16", llamacpp=root)
    run.assert_called_once()
    cmd = run.call_args[0][0]
    assert cmd[0] == "python"
    assert cmd[1].endswith("convert_hf_to_gguf.py")
    assert str(input_dir.resolve()) in cmd
    assert "--outfile" in cmd
    assert str(output.resolve()) in cmd
    assert "--outtype" in cmd
    assert "bf16" in cmd


def test_quantize_invokes_llama_quantize(tmp_path):
    root = _fake_llamacpp(tmp_path / "lc")
    src = tmp_path / "in.gguf"
    src.touch()
    dst = tmp_path / "out.gguf"

    with patch("subprocess.run") as run:
        quantize(src, dst, level="Q4_K_M", llamacpp=root)
    cmd = run.call_args[0][0]
    assert cmd[0].endswith("llama-quantize")
    assert cmd[1] == str(src.resolve())
    assert cmd[2] == str(dst.resolve())
    assert cmd[3] == "Q4_K_M"
