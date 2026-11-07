from unittest.mock import patch

from pumice.gguf_setup import install


def test_install_skips_when_already_present(tmp_path, capsys):
    prefix = tmp_path / "lc"
    prefix.mkdir()
    (prefix / "convert_hf_to_gguf.py").write_text("# stub\n")

    with patch("subprocess.run") as run:
        result = install(prefix=prefix)
    assert result == prefix.resolve()
    run.assert_not_called()
    out = capsys.readouterr().out
    assert "already installed" in out


def test_install_shells_git_clone_and_make(tmp_path):
    prefix = tmp_path / "lc"

    def fake_run(cmd, **kwargs):
        # Simulate git clone populating the directory.
        if cmd[0] == "git":
            prefix.mkdir(parents=True, exist_ok=True)
            (prefix / "convert_hf_to_gguf.py").write_text("# stub\n")

        class R:
            returncode = 0

        return R()

    with patch("subprocess.run", side_effect=fake_run) as run:
        install(prefix=prefix, pin="b9999", cuda=True)

    calls = [c.args[0] for c in run.call_args_list]
    git_call = next(c for c in calls if c[0] == "git")
    assert "clone" in git_call
    assert "--depth" in git_call
    assert "--branch" in git_call
    assert "b9999" in git_call

    make_call = next(c for c in calls if c[0] == "make")
    assert "GGML_CUDA=1" in make_call


def test_install_without_cuda_omits_flag(tmp_path):
    prefix = tmp_path / "lc"

    def fake_run(cmd, **kwargs):
        if cmd[0] == "git":
            prefix.mkdir(parents=True, exist_ok=True)
            (prefix / "convert_hf_to_gguf.py").write_text("# stub\n")

        class R:
            returncode = 0

        return R()

    with patch("subprocess.run", side_effect=fake_run) as run:
        install(prefix=prefix, cuda=False)

    calls = [c.args[0] for c in run.call_args_list]
    make_call = next(c for c in calls if c[0] == "make")
    assert "GGML_CUDA=1" not in make_call


def test_install_with_no_build_skips_make(tmp_path):
    """--no-build is the lightweight path for conversion-only setups: clones the
    repo, skips the C++ build."""
    prefix = tmp_path / "lc"

    def fake_run(cmd, **kwargs):
        if cmd[0] == "git":
            prefix.mkdir(parents=True, exist_ok=True)
            (prefix / "convert_hf_to_gguf.py").write_text("# stub\n")

        class R:
            returncode = 0

        return R()

    with patch("subprocess.run", side_effect=fake_run) as run:
        install(prefix=prefix, build=False)

    calls = [c.args[0] for c in run.call_args_list]
    assert any(c[0] == "git" for c in calls)
    assert not any(c[0] == "make" for c in calls)
