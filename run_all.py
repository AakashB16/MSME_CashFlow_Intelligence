"""Runs the whole project from the preserved raw files. About 9 minutes on 2 CPU cores.  Usage: python run_all.py [--skip-models] [--skip-notebooks]"""
import subprocess, sys, time
from pathlib import Path
S = ["ingest","features","database","stats_analysis","ml_models","experiment","kpi_and_export","tableau_workbook","preview","report","build_notebooks"]
if "--skip-models" in sys.argv: S.remove("ml_models")
if "--skip-notebooks" in sys.argv: S.remove("build_notebooks")
root = Path(__file__).parent; t0 = time.time()
for s in S:
    print(f"\n=== {s} ===", flush=True); subprocess.run([sys.executable, str(root/"src"/f"{s}.py")], check=True, cwd=root)
print(f"\n=== tests ===", flush=True); subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], check=True, cwd=root); print(f"\nFinished in {(time.time()-t0)/60:.1f} minutes")
