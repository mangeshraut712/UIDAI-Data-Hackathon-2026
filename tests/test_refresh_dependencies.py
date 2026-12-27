"""Only a requested refresh gates subsequent consumers of processed data."""
import sys

import pytest

import run_analysis


@pytest.mark.parametrize("refresh", ["failed", "missing", "successful", "omitted"])
def test_refresh_controls_dependent_modules(refresh, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_analysis, "check_environment", lambda: True)
    modules = ["advanced_analytics", "interactive_dashboard"]
    if refresh != "omitted":
        modules.insert(0, "comprehensive_analysis")
    monkeypatch.setattr(sys, "argv", ["run_analysis.py", "--modules", *modules])
    if refresh == "missing":
        monkeypatch.setattr(run_analysis, "__file__", str(tmp_path / "run_analysis.py"))
        for folder, name in [("analysis", "advanced_analytics"), ("visualization", "interactive_dashboard")]:
            file = tmp_path / "src" / folder / (name + ".py")
            file.parent.mkdir(parents=True)
            file.touch()

    executed = []

    def execute(path, description, timeout):
        executed.append(path.stem)
        return path.stem != "comprehensive_analysis" or refresh == "successful"

    monkeypatch.setattr(run_analysis, "execute_module", execute)
    result = run_analysis.main()
    summary = capsys.readouterr().out.split("FINAL PIPELINE SUMMARY")[-1]
    if refresh in ("failed", "missing"):
        assert result == 1
        assert executed == ([] if refresh == "missing" else ["comprehensive_analysis"])
        assert summary.count("SKIPPED") == 2
        assert "0/3 Modules Succeeded" in summary
    else:
        assert result == 0
        assert executed == modules
        assert "SKIPPED" not in summary
