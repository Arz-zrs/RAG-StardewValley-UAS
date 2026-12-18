import argparse
from src.residency import ensure_judge
from src.evaluate import run as judge_run
from src.report import run as report_run

p = argparse.ArgumentParser()
p.add_argument("--config", default="ABCDE")
p.add_argument("--report-only", action="store_true")
a = p.parse_args()
if not a.report_only:
    ensure_judge()
    judge_run(a.config)
report_run()