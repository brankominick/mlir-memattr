"""Generate option strings for one-shot bufferization from ./options.yaml
This module is the only reader of pipeline/options.yaml. 
Run from repo root: e.g. python -m pipeline.optgen --layout identity --run full
"""

from __future__ import annotations

import argparse
import pathlib
import yaml

CONFIG = pathlib.Path(__file__).parent.resolve() / "options.yaml"
RUNS = ("analysis-only", "full")


def load(path: pathlib.Path = CONFIG) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)

def pre_bufferization(config: dict) -> str:
    return config["pipeline"]["pre_bufferization"]

def layouts(config: dict) -> list[str]:
    """Names of the layout presets, in file order."""
    return list(config["layouts"])

def pin_commit(config: dict) -> str:
    """The LLVM commit whose defaults verified_defaults records."""
    return config["pin"]["commit"]


def _render(pairs: list[tuple[str, object]]) -> str:
    """Render option pairs the way mlir-opt accepts them."""
    out = []
    for key, value in pairs:
        if not type(value) in {bool, str, int}:
            raise ValueError(f"Invalid option specified for {key}: {value!r}")
        if value is True:
            out.append(key)
        elif value is False:
            out.append(f"{key}=false")
        else:
            out.append(f"{key}={value}")
    return " ".join(out)

def _pairs(config: dict, layout: str, run: str) -> list[tuple[str, object]]:
    # validate inputs
    if run not in RUNS:
        raise ValueError(f"unknown run: {run!r}\nknown runs: {list(RUNS)}")
    layouts = config["layouts"]
    if layout not in layouts:
        raise KeyError(f"unknown layout {layout!r}\nknown layouts: {sorted(layouts)}")
    preset = layouts[layout]
    if not isinstance(preset, dict):
        raise TypeError(f"layouts.{layout} must be a mapping. Got {preset!r}")
    common, delta = config["common"], config["analysis_only_delta"]

    seen = dict()
    for name, section in (("common", common), (f"layouts.{layout}", preset), ("analysis_only_delta", delta)):
        for key in section:
            if key in seen:
                raise ValueError(f"option {key!r} is in both {seen[key]} and {name}")
            seen[key] = name

    pairs = [*common.items(), *preset.items()]
    if run == "analysis-only":
        pairs += delta.items()
    return pairs

def options(config: dict, layout: str, run: str) -> str:
    return _render(_pairs(config, layout, run))

def delta_tokens(config: dict) -> list[str]:
    return _render(list(config["analysis_only_delta"].items())).split()

def pass_spec(config: dict, layout: str, run: str = "full") -> str:
    """format options for one run as a pass spec. The default, the full run, is
    attrib-opt's --attrib-probe-pipeline; instrument validation also runs analysis-only."""
    return "one-shot-bufferize{" + options(config, layout, run) + "}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    ap.add_argument("--layout", required=True)
    ap.add_argument("--run", required=True, choices=RUNS)
    ap.add_argument("--config", type=pathlib.Path, default=CONFIG)
    args = ap.parse_args()

    cfg = load(args.config)
    known = layouts(cfg)
    if args.layout not in known:
        ap.error(f"invalid --layout {args.layout!r} (choose from {', '.join(known)})")

    print(options(cfg, args.layout, args.run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
