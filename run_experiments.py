"""Run an experimental suite in a new directory so archived results remain unchanged."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SUITES = {
    "math": [
        ["check_section3.py"], ["check_offline_soem.py"], ["check_audit.py"]
    ],
    "simon": [
        ["qiskit_algorithm3.py", "--out", "."],
    ],
    "comparison": [
        ["compare_qiskit.py", "--out", "."], ["reproduce_valid_A.py"],
    ],
    "resources": [
        ["resource_scan.py", "--out", "."],
    ],
    "offline": [
        ["offline_sim.py", "--out", "."],
        ["offline_recovery.py"], ["offline_multi_compact.py"], ["verify_xor_oracle.py"],
    ],
    "soem": [
        ["soem_check.py"], ["soem_rank_dp.py"], ["soem_endtoend.py"],
    ],
}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--suite", choices=[*SUITES, "all"], required=True)
parser.add_argument("--out", type=Path)
args = parser.parse_args()
timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
out = (args.out or ROOT / "runs" / f"{args.suite}-{timestamp}").resolve()
out.mkdir(parents=True, exist_ok=False)
for f in sorted((ROOT / "experiments").glob("*.py")):
    shutil.copy2(f, out / f.name)
names = list(SUITES) if args.suite == "all" else [args.suite]
for name in names:
    for cmd in SUITES[name]:
        log = out / (Path(cmd[0]).stem + ".log")
        print("Running", *cmd, flush=True)
        with log.open("w", encoding="utf-8") as fh:
            subprocess.run([sys.executable, *cmd], cwd=out, stdout=fh, stderr=subprocess.STDOUT, check=True)
print(f"Completed {args.suite}; outputs: {out}")
