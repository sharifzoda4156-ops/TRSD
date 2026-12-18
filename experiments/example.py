"""Replay a public fixture from any checkout."""
import json
from pathlib import Path

from src.trsd import expand, matches, measure


def main():
    data = json.loads((Path(__file__).resolve().parents[1] / "results/example.json").read_text())
    expected = data.pop("tensor")
    n, q = data["n"], data["q"]
    tensor = expand(n, q, data["terms"])
    y = measure(n, q, data["rows"], tensor)
    if tensor != expected or not matches(**data):
        raise SystemExit("fixture mismatch")
    print(f"T = {tensor}\ny = {y}\nOK")


if __name__ == "__main__":
    main()
