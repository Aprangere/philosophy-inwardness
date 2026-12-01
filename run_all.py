# run_all.py: reproduces every table and figure from data/. No model or web service is called.
#   python run_all.py            all scripts, in order
#   python run_all.py 05         from script 05 onwards
import glob
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)


def find_rscript():
    found = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if found:
        return found
    installed = sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe"))      # Windows, R not on the PATH
    if installed:
        return installed[-1]
    sys.exit("Rscript not found: add R to the PATH or set the RSCRIPT environment variable.")


if not os.path.exists("data/names/annotations_raw.xlsx"):
    sys.exit("data/ is missing: download the data archive and unzip it in the repository root (see README.md).")
start_at = sys.argv[1] if len(sys.argv) > 1 else "00"
rscript = find_rscript()
for script in sorted(glob.glob("analysis/[0-9][0-9]_*")):
    if os.path.basename(script)[:2] < start_at:
        continue
    print(f"\n=== {script}", flush=True)
    t = time.time()
    command = [rscript if script.endswith(".R") else sys.executable, script]
    result = subprocess.run(command, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if result.returncode:
        sys.exit(f"\n{script} failed (exit code {result.returncode}).")
    print(f"=== done in {time.time() - t:.0f} s", flush=True)
print("\nAll results are in results/tables/ and results/figures/.")
