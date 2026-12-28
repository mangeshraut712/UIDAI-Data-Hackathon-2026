#!/usr/bin/env python3
"""
UIDAI Aadhaar Analysis Pipeline - Premium Executive Edition
Orchestrates complete analysis workflow for the 2026 Hackathon
"""

import sys
import time
from pathlib import Path
import subprocess
import threading
import warnings
import argparse
import os

# Silence non-critical library warnings in the main orchestrator
warnings.filterwarnings('ignore')

# ANSI Color Codes for Premium Terminal Output
C = {
    "HEADER": "\033[95m",
    "BLUE": "\033[94m",
    "CYAN": "\033[96m",
    "GREEN": "\033[92m",
    "YELLOW": "\033[93m",
    "RED": "\033[91m",
    "BOLD": "\033[1m",
    "UNDERLINE": "\033[4m",
    "END": "\033[0m",
}

def check_environment():
    """Verify Python version and dependencies"""
    print(f"{C['CYAN']}Checking environment...{C['END']}")
    
    python_version = sys.version_info
    if python_version < (3, 9):
        print(f"{C['RED']}Error: Python {python_version.major}.{python_version.minor} detected{C['END']}")
        print("Requires Python 3.9 or higher")
        return False
    
    print(f"{C['GREEN']}Python {python_version.major}.{python_version.minor}.{python_version.micro} - [OK]{C['END']}")
    return True


MODULE_TIMEOUT_SECONDS = 600


def validate_timeout(seconds):
    """Reject invalid deadlines before launching a child or starting its timer."""
    if not 0 < seconds <= threading.TIMEOUT_MAX:
        raise ValueError(f"timeout must be positive and at most {threading.TIMEOUT_MAX} seconds")


def stream_process(cmd, timeout, emit=print):
    """Run cmd, emitting its output live; kill it after `timeout` seconds.

    Returns (returncode, timed_out). Reading stdout blocks until the child
    exits, so a wait(timeout=...) after the read loop can never time out;
    a timer has to kill the child instead.
    """
    validate_timeout(timeout)
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    timed_out = threading.Event()

    def kill():
        timed_out.set()
        process.kill()

    timer = threading.Timer(timeout, kill)
    with process:
        try:
            timer.start()
            for line in process.stdout:
                emit(f"  {line.strip()}")
            process.wait()
        finally:
            timer.cancel()
            # A broken output stream or interrupt must not leave a module
            # writing results after its caller has stopped supervising it.
            if process.poll() is None:
                process.kill()
    return process.returncode, timed_out.is_set()


def execute_module(module_path, description, timeout=MODULE_TIMEOUT_SECONDS):
    """Run analysis module and capture output"""
    print(f"\n{C['BOLD']}{C['BLUE']}{'='*80}{C['END']}")
    print(f"{C['BOLD']}RUNNING: {description}{C['END']}")
    print(f"{C['BLUE']}{'='*80}{C['END']}")
    
    start = time.time()
    
    try:
        # Run with real-time output stream; the timer kills a hung module (NNs need time).
        returncode, timed_out = stream_process(
            [sys.executable, str(module_path)], timeout
        )
        if timed_out:
            raise subprocess.TimeoutExpired([sys.executable, str(module_path)], timeout)

        duration = time.time() - start
        if returncode == 0:
            print(f"\n{C['GREEN']}[DONE] SUCCESS:{C['END']} {description}")
            print(f"{C['CYAN']}Duration:{C['END']} {duration:.1f}s")
            return True
        else:
            print(f"\n{C['RED']}[FAIL] FAILED:{C['END']} {description}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"\n{C['RED']}[TIME] TIMEOUT:{C['END']} {description} exceeded {timeout:g} seconds")
        return False
    except Exception as e:
        print(f"\n{C['RED']}[ERR] ERROR:{C['END']} {str(e)}")
        return False


def main():
    """Execute complete analysis pipeline"""
    print("\n" + f"{C['HEADER']}{C['BOLD']}{'='*80}{C['END']}")
    print(f"{C['HEADER']}{C['BOLD']}         UIDAI AADHAAR ANALYSIS PIPELINE - 2026 EDITION{C['END']}")
    print(f"{C['HEADER']}{C['BOLD']}{'='*80}{C['END']}\n")
    
    if not check_environment():
        sys.exit(1)
    
    parser = argparse.ArgumentParser(description="Run UIDAI analysis in a selected data workspace")
    parser.add_argument('--base-dir', type=Path, default=Path.cwd())
    parser.add_argument('--timeout', type=float, default=600, help='Positive per-module timeout in seconds')
    parser.add_argument('--modules', nargs='+', choices=['comprehensive_analysis', 'advanced_analytics',
        'iit_level_analytics', 'premium_visualizations', 'wow_factor', 'generate_infographic',
        'interactive_dashboard'])
    args = parser.parse_args()
    try:
        validate_timeout(args.timeout)
    except ValueError as error:
        parser.error(f'--{error}')
    workspace = args.base_dir.resolve()
    if not workspace.is_dir():
        parser.error('--base-dir must be an existing directory')
    base_dir = Path(__file__).resolve().parent
    os.chdir(workspace)

    
    # Analysis pipeline configuration
    pipeline = [
        (
            base_dir / "src/analysis/comprehensive_analysis.py",
            "Initial Data Loading & Statistical Rigor"
        ),
        (
            base_dir / "src/analysis/advanced_analytics.py",
            "Advanced Machine Learning Suite"
        ),
        (
            base_dir / "src/analysis/iit_level_analytics.py",
            "IIT-Level Advanced Modeling (t-SNE/Prophet/Monte-Carlo)"
        ),
        (
            base_dir / "src/visualization/premium_visualizations.py",
            "Publication-Quality Chart Generation (01-08)"
        ),
        (
            base_dir / "src/visualization/wow_factor.py",
            "Interactive Dashboards & Policy ROI"
        ),
        (
            base_dir / "src/visualization/generate_infographic.py",
            "Executive Summary Infographic"
        ),
        (
            base_dir / "src/visualization/interactive_dashboard.py",
            "Deployment-Ready HTML Dashboard"
        ),
    ]
    
    if args.modules:
        pipeline = [(path, description) for path, description in pipeline if path.stem in args.modules]

    # Execute pipeline
    results = []
    total_start = time.time()
    
    # Every stage after the optional refresh reads its processed tables.
    refresh_failed = False
    for module_path, description in pipeline:
        if refresh_failed:
            results.append((description, "SKIPPED"))
            continue
        if not module_path.exists():
            print(f"{C['YELLOW']}! Warning: {module_path.name} not found, failed{C['END']}")
            success = False
        else:
            success = execute_module(module_path, description, args.timeout)
        results.append((description, "SUCCESS" if success else "FAILED"))
        if module_path.stem == "comprehensive_analysis" and not success:
            refresh_failed = True
            print("Data refresh failed. Skipping stages that require refreshed tables.")
    
    # Summary
    print("\n" + f"{C['BOLD']}{'='*80}{C['END']}")
    print(f"{C['BOLD']}                         FINAL PIPELINE SUMMARY{C['END']}")
    print(f"{C['BOLD']}{'='*80}{C['END']}")
    
    colors = {"SUCCESS": C["GREEN"], "FAILED": C["RED"], "SKIPPED": C["YELLOW"]}
    for description, status in results:
        print(f"[{colors[status]}{status:<7}{C['END']}] | {description}")

    total_duration = time.time() - total_start
    success_count = sum(1 for _, status in results if status == "SUCCESS")
    
    print(f"\n{C['BOLD']}Final Status:{C['END']} {success_count}/{len(results)} Modules Succeeded")
    print(f"{C['BOLD']}Total Execution Time:{C['END']} {total_duration/60:.1f} minutes")
    
    if success_count == len(results):
        print(f"\n{C['BOLD']}{C['GREEN']}COMPLETED: ALL SYSTEMS GO! YOUR SUBMISSION IS READY FOR THE 1ST PRIZE!{C['END']}\n")
        return 0
    else:
        print(f"\n{C['BOLD']}{C['YELLOW']}! SOME MODULES REQUIRING ATTENTION OR TIMED OUT.{C['END']}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
