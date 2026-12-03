"""Command line entry point: train, save the time series, draw figures.

    python main.py                     # default experiment (seed 42, 10k steps)
    python main.py --steps 200 --viz all --out runs/smoke
    python main.py --config my_run.json --no-normalize
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import visualize
from config import Config
from network import MLP
from train import run_training, save_summary, save_traces

CONFIG_FIELDS = (
    "steps",
    "learning_rate",
    "seed",
    "out_dir",
    "viz",
    "normalize",
    "observe",
    "stft",
    "stft_window",
    "stft_hop",
    "init",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NBLH: 3-6-2 transparent training experiment")
    p.add_argument("--config", type=str, default=None, help="JSON file overriding the defaults")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--lr", dest="learning_rate", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", dest="out_dir", type=str, default=None)
    p.add_argument("--viz", choices=("none", "heatmaps", "all"), default=None)
    p.add_argument("--normalize", dest="normalize", action="store_true", default=None)
    p.add_argument("--no-normalize", dest="normalize", action="store_false")
    p.add_argument("--observe", dest="observe", action="store_true", default=None)
    p.add_argument("--no-observe", dest="observe", action="store_false")
    p.add_argument("--stft", dest="stft", action="store_true", default=None)
    p.add_argument("--stft-window", type=int, default=None)
    p.add_argument("--stft-hop", type=int, default=None)
    p.add_argument("--init", choices=("he_normal", "xavier_uniform"), default=None)
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    data = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    overrides = {
        name: getattr(args, name)
        for name in CONFIG_FIELDS
        if getattr(args, name) is not None
    }
    data.update(overrides)
    return Config.from_dict(data)


def _print_matrix(name: str, arr, indent: str = "  ") -> None:
    print(f"{indent}{name} =")
    for row in arr:
        print(indent + "  [ " + "  ".join(f"{v: .6f}" for v in row) + " ]")


def main(argv: list[str] | None = None) -> int:
    cfg = build_config(parse_args(argv))

    print(f"parameters : {MLP.param_count()}")
    print(f"steps      : {cfg.steps}")
    print(f"learning   : {cfg.learning_rate}")
    print(f"seed       : {cfg.seed}   init: {cfg.init}")
    print(f"normalize  : {cfg.normalize}   observe: {cfg.observe}")
    print(f"output     : {cfg.out_dir}")
    print()

    result = run_training(cfg, observe=cfg.observe, progress=True)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    traces_path = None
    if result["traces"] is not None:
        traces_path = save_traces(result["traces"], out_dir / "traces.npz")
    summary_path = save_summary(result["summary"], out_dir / "summary.json")
    with open(out_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2, ensure_ascii=False)

    summary = result["summary"]
    print()
    print(f"first loss : {summary['first_loss']:.6f}")
    print(f"final loss : {summary['final_loss']:.6f}")
    print(f"train acc  : {summary['train_accuracy']:.4f}")
    print(f"test  acc  : {summary['test_accuracy']:.4f}")
    print()
    net = result["net"]
    _print_matrix("W1", net.W1)
    _print_matrix("b1", net.b1)
    _print_matrix("W2", net.W2)
    _print_matrix("b2", net.b2)
    print()

    if traces_path is not None:
        print(f"time series: {traces_path}")
    print(f"summary    : {summary_path}")

    figures = []
    if not cfg.observe:
        print("observation disabled: no time or frequency artifacts were produced")
    else:
        figures = visualize.make_all(cfg, result["traces"], out_dir)
        if figures:
            print(f"figures    : {len(figures)} file(s) under {out_dir}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
