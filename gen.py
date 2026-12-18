import argparse
from src.residency import ensure_generator
from src.generate import run

p = argparse.ArgumentParser()
p.add_argument("--config", default="ABCDE")
a = p.parse_args()
ensure_generator()
run(a.config)