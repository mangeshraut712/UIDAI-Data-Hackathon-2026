"""Execute the real CLI with synthetic aggregate counts in a disposable workspace."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
mode = sys.argv[1]
with tempfile.TemporaryDirectory(prefix='uidai-qa-') as temp:
    workspace = Path(temp)
    env = {**os.environ, 'MPLBACKEND': 'Agg'}
    if mode == 'timeout':
        isolated_cli = workspace / 'run_analysis.py'
        isolated_cli.write_text((ROOT / 'run_analysis.py').read_text())
        module = workspace / 'src/analysis/comprehensive_analysis.py'
        module.parent.mkdir(parents=True)
        module.write_text("import os, time\nfrom pathlib import Path\nPath('child.pid').write_text(str(os.getpid()))\ntime.sleep(20)\nPath('unexpected').touch()\n")
        result = subprocess.run([sys.executable, str(isolated_cli), '--base-dir', str(workspace), '--modules', 'comprehensive_analysis', '--timeout', '0.3'], capture_output=True, text=True, env=env, timeout=10)
        pid = int((workspace / 'child.pid').read_text())
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        print(json.dumps({'code': result.returncode, 'timeout': 'TIMEOUT' in result.stdout, 'alive': alive, 'late_output': (workspace / 'unexpected').exists()}))
        sys.exit(0)
    if mode == 'missing-module':
        isolated_cli = workspace / 'run_analysis.py'
        isolated_cli.write_text((ROOT / 'run_analysis.py').read_text())
        result = subprocess.run([sys.executable, str(isolated_cli), '--base-dir', str(workspace)], capture_output=True, text=True, env=env, timeout=30)
        print(json.dumps({'code': result.returncode, 'summary': '0/7 Modules Succeeded' in result.stdout}))
        sys.exit(0)
    if mode == 'invalid':
        result = subprocess.run([sys.executable, str(ROOT / 'run_analysis.py'), '--base-dir', str(workspace / 'absent')], capture_output=True, text=True, env=env, timeout=30)
        print(json.dumps({'code': result.returncode, 'valid_error': 'existing directory' in result.stderr}))
        sys.exit(0)
    if mode == 'empty':
        result = subprocess.run([sys.executable, str(ROOT / 'run_analysis.py'), '--base-dir', str(workspace), '--modules', 'comprehensive_analysis'], capture_output=True, text=True, env=env, timeout=30)
        print(json.dumps({'code': result.returncode, 'failed': 'FAILED' in result.stdout, 'outputs': list(workspace.rglob('*.parquet'))}))
        sys.exit(0)
    groups = {'enrolment': ['age_0_5', 'age_5_17', 'age_18_greater'], 'demographic': ['demo_age_5_17', 'demo_age_17_'], 'biometric': ['bio_age_5_17', 'bio_age_17_']}
    for group, columns in groups.items():
        directory = workspace / 'data/raw' / f'api_data_aadhar_{group}'
        directory.mkdir(parents=True)
        rows = []
        for day in range(120):
            for state_id, state in enumerate(['Maharashtra', 'Karnataka', 'Gujarat', 'Rajasthan', 'Punjab', 'Kerala', 'Tamil Nadu', 'Telangana', 'Haryana', 'Assam', 'Odisha', 'Bihar']):
                row = {'date': (pd.Timestamp('2025-01-01') + pd.Timedelta(days=day)).strftime('%d-%m-%Y'), 'state': state, 'district': f'Synthetic district {state_id}', 'pincode': 100000 + state_id}
                row.update({col: 10 + day % 13 + state_id * (day % 7 + 1) + i for i, col in enumerate(columns)})
                rows.append(row)
        pd.DataFrame(rows[:135]).to_csv(directory / 'a.csv', index=False)
        pd.DataFrame(rows[135:]).to_csv(directory / 'b.csv', index=False)
    command = [sys.executable, str(ROOT / 'run_analysis.py'), '--base-dir', str(workspace)]
    if mode != 'full':
        command += ['--modules', 'comprehensive_analysis', 'generate_infographic', 'interactive_dashboard']
    result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=300)
    if result.returncode:
        # Synthetic-only output; no original dataset is ever accessed.
        start = result.stdout.find('Traceback')
        print(result.stdout[start:result.stdout.find('[FAIL]', start)] if start >= 0 else result.stdout[-1000:], file=sys.stderr)
    tables = {g: pd.read_parquet(workspace / 'data/processed' / f'{g}_combined.parquet') for g in groups} if result.returncode == 0 else {}
    dashboard = workspace / 'visualizations/interactive/dashboard.html'
    if mode == 'browser':
        if result.returncode:
            sys.exit(result.returncode)
        def totals(group):
            return tables[group].groupby('state')[groups[group]].sum().sum(axis=1)

        ratios = (totals('demographic') / totals('enrolment')).to_dict()
        browser = subprocess.run(
            ['node', str(ROOT / 'tests/tester-army/dashboard.mjs'), str(dashboard), json.dumps(ratios)],
            capture_output=True, text=True, env=env, timeout=60,
        )
        if browser.returncode:
            print(browser.stderr, file=sys.stderr)
            sys.exit(browser.returncode)
        print(browser.stdout)
        sys.exit(0)
    plots = list(workspace.glob('visualizations/infographics/*.png'))
    print(json.dumps({'code': result.returncode, 'rows': {g: len(t) for g,t in tables.items()}, 'states': {g: t.state.nunique() for g,t in tables.items()}, 'totals_valid': all(int(tables[g][col].sum()) == sum(10 + day % 13 + state_id * (day % 7 + 1) + i for day in range(120) for state_id in range(12)) for g,cols in groups.items() if g in tables for i,col in enumerate(cols)), 'advanced_complete': 'ALL ADVANCED ANALYSES COMPLETE' in result.stdout, 'iit_complete': 'ALL IIT-LEVEL ANALYSES COMPLETE' in result.stdout, 'charts_valid': all(p.read_bytes().startswith(b'\x89PNG\r\n\x1a\n') and p.stat().st_size > 1000 for p in workspace.glob('visualizations/charts/*.png')), 'charts': len(list(workspace.glob('visualizations/charts/*.png'))), 'plots': len(plots), 'plot_bytes': min((p.stat().st_size for p in plots), default=0), 'dashboard': dashboard.exists() and 'Plotly' in dashboard.read_text(), 'summary': ('7/7 Modules Succeeded' if mode == 'full' else '3/3 Modules Succeeded') in result.stdout}))
