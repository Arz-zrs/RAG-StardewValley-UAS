import argparse
from src.chat import run
p = argparse.ArgumentParser(description="Interactive Stardew RAG chat")
p.add_argument("--config", default="E")
p.add_argument("--rewrite", action="store_true")
a = p.parse_args()
run(a.config, a.rewrite)