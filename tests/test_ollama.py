from pathlib import Path
from unittest.mock import patch

import pytest

from pumice.ollama import build_modelfile, install


def test_build_modelfile_default():
    body = build_modelfile("/tmp/model.gguf")
    assert "FROM /tmp/model.gguf" in body
    assert "PARAMETER num_ctx 32768" in body
    assert 'TEMPLATE "{{ .Prompt }}"' in body


def test_build_modelfile_custom_ctx_and_extras():
    body = build_modelfile(
        "/tmp/model.gguf",
        num_ctx=4096,
        template="chat:{{ .Prompt }}",
        extra_parameters={"temperature": 0.7, "top_p": 0.9},
    )
    assert "PARAMETER num_ctx 4096" in body
    assert "PARAMETER temperature 0.7" in body
    assert "PARAMETER top_p 0.9" in body
    assert 'TEMPLATE "chat:{{ .Prompt }}"' in body


def test_build_modelfile_escapes_double_quotes():
    body = build_modelfile("/tmp/model.gguf", template='a "quoted" string')
    assert 'TEMPLATE "a \\"quoted\\" string"' in body


def test_install_runs_ollama_create(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.touch()
    with patch("subprocess.run") as run:
        install(gguf, name="pumice-test", num_ctx=1024)
    run.assert_called_once()
    cmd = run.call_args[0][0]
    assert cmd[0] == "ollama"
    assert cmd[1:3] == ["create", "pumice-test"]
    assert cmd[3] == "-f"
    # The Modelfile path should have been written and passed in.
    modelfile_path = Path(cmd[4])
    assert modelfile_path.suffix == ".Modelfile"


def test_install_raises_when_gguf_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        install(tmp_path / "nope.gguf", name="x")
