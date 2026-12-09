#!/usr/bin/env python3
import argparse
from pathlib import Path
from rough_dml.config import load_config
from rough_dml.market import calibrate_market_file
from rough_dml.utils import resolve_device


def main():
    p = argparse.ArgumentParser(description="Calibrate a trained rough-DML surrogate to market IV CSV data")
    p.add_argument("--csv", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--config", default="configs/standard.yaml")
    p.add_argument("--output", default="outputs/market")
    p.add_argument("--device", default="auto")
    p.add_argument("--min-quotes", type=int, default=12)
    a = p.parse_args()
    cfg = load_config(a.config)
    out = calibrate_market_file(a.csv, a.model, cfg, a.output, resolve_device(a.device), a.min_quotes)
    print(out.to_string(index=False) if len(out) else "No dates had enough in-range quotes.")


if __name__ == "__main__":
    main()
