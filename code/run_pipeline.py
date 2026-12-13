"""Run notebook-derived stages in a shared experiment namespace.

Usage: python code/run_pipeline.py training
       python code/run_pipeline.py optimization

Requires a Kaggle-compatible GPU environment and authorized input files.
Edit stage 01_configuration.py for input paths before running.
"""
import argparse
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent

def run_pipeline(pipeline):
    manifest = json.loads((ROOT / "stages.json").read_text())
    namespace = {"__name__": "__main__", "__builtins__": __builtins__}
    for filename in manifest[pipeline]:
        path = ROOT / pipeline / filename
        print(f"Running {pipeline}/{filename}", flush=True)
        namespace["__file__"] = str(path)
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return namespace

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", choices=["training", "optimization"])
    run_pipeline(parser.parse_args().pipeline)
