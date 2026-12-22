"""Compare a full local run with all published summaries, excluding run-specific IDs."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def summaries():
    yield "formula", {
        mode: read(f"results/{mode}/evaluation.json")["metrics"]
        for mode in ("bow", "dense")
    }
    yield "crossfit", read("results/r2/scores.json")
    yield "clones", read("results/r2/clones.json")["report"]
    yield "partition", read("results/r3/partition.json")["audit"]
    yield "decomposition", read("results/r3/decomposition.json")["results"]
    for name in ("scores", "pool_scores", "swap_scores", "signal_scores"):
        yield name, read(f"results/r3/{name}.json")


def stable_fields(obj):
    # Some metadata includes hashes of intermediate files containing wall times.
    obj.pop("source", None)
    if "meta" in obj:
        for key in ("seconds", "source", "features", "predictions", "index", "python", "numpy"):
            obj["meta"].pop(key, None)
    return obj


def compare(expected, actual, path):
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{path}: keys differ {expected.keys() ^ actual.keys()}")
        for key in expected:
            compare(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            raise ValueError(f"{path}: lengths differ")
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{path}[{i}]")
    elif isinstance(expected, float) and isinstance(actual, float):
        if not math.isclose(expected, actual, abs_tol=1e-10, rel_tol=0.0):
            raise ValueError(f"{path}: expected {expected}, found {actual}")
    elif type(expected) != type(actual) or expected != actual:
        raise ValueError(f"{path}: expected {expected!r}, found {actual!r}")


if __name__ == "__main__":
    for name, run in summaries():
        reference = read(f"evidence/{name}.json")
        compare(stable_fields(reference), stable_fields(run), name)
        print(f"OK {name}")
