"""Run all B validation experiments and figures in isolated processes."""
import subprocess
import sys
from common.data_loader import ROOT

if __name__ == "__main__":
    for name in ("stats", "waveforms", "run", "plots", "padding", "analysis"):
        subprocess.run([sys.executable, "-m", "features." + name], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "summarize.py"], cwd=ROOT, check=True)
