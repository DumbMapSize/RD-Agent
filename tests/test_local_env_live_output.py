import sys

import pytest

from rdagent.utils.env import LocalConf, LocalEnv


@pytest.mark.parametrize("live_output", [True, False])
def test_local_env_drains_large_stdout_and_stderr_without_deadlock(tmp_path, live_output):
    script = tmp_path / "emit_both.py"
    script.write_text(
        "import sys\n"
        "for i in range(2000):\n"
        "    sys.stdout.write(f'OUT-{i:04d}-' + 'x' * 120 + '\\n')\n"
        "    sys.stdout.flush()\n"
        "    sys.stderr.write(f'ERR-{i:04d}-' + 'y' * 120 + '\\n')\n"
        "    sys.stderr.flush()\n",
        encoding="utf-8",
    )

    env = LocalEnv(
        conf=LocalConf(default_entry="true", live_output=live_output, enable_cache=False, extra_volumes={})
    )
    output, code = env._run(entry=f'"{sys.executable}" "{script}"', local_path=str(tmp_path))

    assert code == 0
    assert "OUT-0000-" in output
    assert "OUT-1999-" in output
    assert "ERR-0000-" in output
    assert "ERR-1999-" in output


def test_local_env_preserves_nonzero_exit_code_with_stderr(tmp_path):
    script = tmp_path / "fail.py"
    script.write_text(
        "import sys\n"
        "sys.stderr.write('boom-stderr\\n')\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )

    env = LocalEnv(conf=LocalConf(default_entry="true", live_output=True, enable_cache=False, extra_volumes={}))
    output, code = env._run(entry=f'"{sys.executable}" "{script}"', local_path=str(tmp_path))

    assert code == 7
    assert "boom-stderr" in output
