from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CHECKS = RESULTS / "checks"
EXPS = RESULTS / "experiments"
FIGS = RESULTS / "figures"
VIDEOS = RESULTS / "videos"
MODELS = RESULTS / "models"
for _p in (DATA, RESULTS, CHECKS, EXPS, FIGS, VIDEOS, MODELS):
    _p.mkdir(parents=True, exist_ok=True)
