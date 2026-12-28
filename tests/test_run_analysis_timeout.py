from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import pytest

from run_analysis import stream_process


def test_stream_process_kills_a_child_that_outlives_the_timeout():
    lines = []
    start = time.time()
    returncode, timed_out = stream_process(
        [sys.executable, "-c", "print('started', flush=True); import time; time.sleep(30)"],
        timeout=0.5,
        emit=lines.append,
    )
    assert timed_out
    assert returncode != 0
    assert time.time() - start < 10
    assert lines == ["  started"]


def test_stream_process_reports_a_normal_exit():
    lines = []
    returncode, timed_out = stream_process(
        [sys.executable, "-c", "print('a'); print('b')"], timeout=30, emit=lines.append
    )
    assert (returncode, timed_out) == (0, False)
    assert lines == ["  a", "  b"]


@pytest.mark.parametrize("seconds", ["nan", "inf", "1e999", str(threading.TIMEOUT_MAX + 1), "0", "-1"])
def test_invalid_deadline_rejected_before_module_starts(tmp_path, seconds):
    cli = tmp_path / "run_analysis.py"
    shutil.copyfile(Path(__file__).resolve().parents[1] / cli.name, cli)
    module = tmp_path / "src/analysis/comprehensive_analysis.py"
    module.parent.mkdir(parents=True)
    module.write_text("from pathlib import Path\nPath('started').touch()\n")
    result = subprocess.run(
        [sys.executable, str(cli), "--timeout", seconds, "--modules", "comprehensive_analysis"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 2, result.stderr
    assert "--timeout must be positive" in result.stderr
    assert not (tmp_path / "started").exists()


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), threading.TIMEOUT_MAX + 1])
def test_stream_process_rejects_unsupported_deadlines_before_launch(seconds):
    with pytest.raises(ValueError, match="timeout"):
        stream_process([sys.executable, "-c", "pass"], seconds)


@pytest.mark.parametrize("error", [BrokenPipeError("output closed"), KeyboardInterrupt()])
def test_failed_output_stops_and_reaps_the_module(monkeypatch, error):
    launch = subprocess.Popen
    children = []

    def record_child(*args, **kwargs):
        child = launch(*args, **kwargs)
        children.append(child)
        return child

    def interrupted(line):
        assert line.strip() == "ready"
        raise error

    monkeypatch.setattr(subprocess, "Popen", record_child)
    try:
        with pytest.raises(type(error)) as caught:
            stream_process(
                [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(30)"],
                timeout=10, emit=interrupted,
            )
        assert caught.value is error
        assert children[0].returncode is not None
        assert children[0].stdout.closed
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
            child.stdout.close()
