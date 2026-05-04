#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║         MOTORSPORT RACE STRATEGY OPTIMIZER  v1.0.0                  ║
║         Hackathon — Smart Decision Making Challenge                  ║
╠══════════════════════════════════════════════════════════════════════╣
║  Finds the optimal pit-stop strategy to minimise total race time     ║
║  using dynamic programming with:                                     ║
║    · Non-linear tyre degradation + cliff modelling                   ║
║    · Fuel-load effect per stint                                      ║
║    · Compound-sequence enumeration with constraint validation        ║
║    · Full path reconstruction & ranked report output                 ║
╚══════════════════════════════════════════════════════════════════════╝

Usage:
    python race_optimizer.py [input.txt] [output.txt]

Defaults to input.txt → output.txt if no arguments are given.
"""

from __future__ import annotations

import sys
import time
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
#  VERSION
# ─────────────────────────────────────────────────────────────────────────────

VERSION = "1.0.0"


# ─────────────────────────────────────────────────────────────────────────────
#  DATA MODELS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TyreCompound:
    """
    Models a single tyre compound's pace and degradation.

    Lap-time formula (age = laps on this set):
        t(age) = base_lap_time
               + (age ^ deg_exponent) * deg_rate   [non-linear wear]
               + cliff_penalty * max(0, age - max_laps + 1)  [cliff]

    The exponent allows sub-linear (exp < 1) or super-linear (exp > 1) wear,
    replicating real tyre behaviour far better than a linear model.
    """
    name:          str
    base_lap_time: float   # seconds, fresh-tyre lap time
    deg_rate:      float   # seconds lost per lap (scaled by exponent)
    deg_exponent:  float   # non-linear wear factor  (1.0 = perfectly linear)
    max_laps:      int     # laps before the 'cliff'
    cliff_penalty: float   # additional seconds per lap after cliff

    def lap_time(self, age: int, fuel_delta: float = 0.0) -> float:
        """Lap time at a given tyre age with an optional fuel-weight penalty."""
        wear  = (age ** self.deg_exponent) * self.deg_rate if age > 0 else 0.0
        cliff = self.cliff_penalty * max(0, age - self.max_laps + 1)
        return self.base_lap_time + wear + cliff + fuel_delta

    def stint_time(self, num_laps: int, fuel_delta_per_lap: float = 0.0) -> float:
        """Sum of all lap times across a stint of `num_laps` laps."""
        return sum(
            self.lap_time(age, fuel_delta_per_lap)
            for age in range(num_laps)
        )


@dataclass
class RaceConfig:
    """Holds every parameter parsed from the input file."""
    track_name:        str
    total_laps:        int
    pit_time_loss:     float   # seconds lost per pit stop
    fuel_burn_per_lap: float   # kg per lap consumed
    fuel_load_effect:  float   # seconds slower per kg of fuel on board
    safety_car_prob:   float   # probability [0,1] used in expected-value calc
    min_compounds:     int     # FIA-style minimum distinct compounds rule
    max_pit_stops:     int     # maximum pit stops allowed
    compounds:         Dict[str, TyreCompound] = field(default_factory=dict)


@dataclass
class Stint:
    """A single tyre stint between pit stops (or start/finish)."""
    compound:   str
    start_lap:  int    # 1-indexed, inclusive
    end_lap:    int    # 1-indexed, inclusive
    num_laps:   int
    time:       float  # total stint time in seconds


@dataclass
class Strategy:
    """A complete race strategy: sequence of stints + aggregated metrics."""
    stints:       List[Stint]
    pit_stops:    int
    total_time:   float
    compound_seq: List[str]

    @property
    def compounds_used(self) -> set:
        return set(self.compound_seq)

    def is_valid(self, config: RaceConfig) -> bool:
        return (
            len(self.compounds_used) >= config.min_compounds
            and self.pit_stops      <= config.max_pit_stops
        )


# ─────────────────────────────────────────────────────────────────────────────
#  INPUT PARSER
# ─────────────────────────────────────────────────────────────────────────────

def _parse_time(s: str) -> float:
    """
    Convert a time string to float seconds.
    Accepts 'M:SS.mmm' (e.g. '1:28.350') or plain seconds (e.g. '88.350').
    """
    s = s.strip()
    if ":" in s:
        minutes, seconds = s.split(":", 1)
        return int(minutes) * 60 + float(seconds)
    return float(s)


def parse_input(filepath: str) -> RaceConfig:
    """
    Parse a structured plain-text file into a RaceConfig.

    Supported sections  (delimited by [SECTION_NAME]):
        [RACE_CONFIG]     — key : value pairs
        [TYRE_COMPOUNDS]  — pipe-delimited rows  NAME | base | rate | exp | max | cliff
    Lines starting with '#' and blank lines are ignored.
    """
    cfg_raw:   Dict[str, str] = {}
    compounds: Dict[str, TyreCompound] = {}
    section: Optional[str] = None

    with open(filepath, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()

            # Skip comments and blanks
            if not line or line.startswith("#"):
                continue

            # Section header
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].upper()
                continue

            if section == "RACE_CONFIG":
                if ":" in line:
                    key, _, val = line.partition(":")
                    cfg_raw[key.strip().lower()] = val.strip()

            elif section == "TYRE_COMPOUNDS":
                # NAME | base_time | deg_rate | deg_exp | max_laps | cliff_penalty
                parts = [p.strip() for p in line.split("|")]
                if len(parts) != 6:
                    print(f"  [!] Line {lineno}: expected 6 pipe-separated fields, got {len(parts)} — skipped.")
                    continue
                name = parts[0]
                try:
                    compounds[name] = TyreCompound(
                        name          = name,
                        base_lap_time = _parse_time(parts[1]),
                        deg_rate      = float(parts[2]),
                        deg_exponent  = float(parts[3]),
                        max_laps      = int(parts[4]),
                        cliff_penalty = float(parts[5]),
                    )
                except ValueError as exc:
                    print(f"  [!] Line {lineno}: could not parse compound '{name}': {exc} — skipped.")

    if not compounds:
        raise ValueError("No valid tyre compounds found in input file.")

    return RaceConfig(
        track_name        = cfg_raw.get("track_name",             "Unknown Circuit"),
        total_laps        = int(cfg_raw.get("total_laps",         "50")),
        pit_time_loss     = float(cfg_raw.get("pit_stop_time_loss","22.0")),
        fuel_burn_per_lap = float(cfg_raw.get("fuel_burn_per_lap", "1.8")),
        fuel_load_effect  = float(cfg_raw.get("fuel_load_effect",  "0.03")),
        safety_car_prob   = float(cfg_raw.get("safety_car_probability", "0.15")),
        min_compounds     = int(cfg_raw.get("min_compounds_used",  "2")),
        max_pit_stops     = int(cfg_raw.get("max_pit_stops",       "3")),
        compounds         = compounds,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  TYRE DEGRADATION UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def _fuel_delta_for_stint(config: RaceConfig, start_lap_dp: int, num_laps: int) -> float:
    """
    Average per-lap fuel-weight penalty for a stint.

    Cars are heavier (slower) early in the race because they carry more fuel.
    We model the average remaining fuel at the midpoint of the stint.
    """
    L          = config.total_laps
    mid_lap    = start_lap_dp + num_laps / 2.0
    avg_fuel   = config.fuel_burn_per_lap * max(0.0, L - mid_lap)
    return config.fuel_load_effect * avg_fuel / max(num_laps, 1)


# ─────────────────────────────────────────────────────────────────────────────
#  STRATEGY OPTIMISER  (dynamic programming)
# ─────────────────────────────────────────────────────────────────────────────

def _optimise_for_sequence(
    config:       RaceConfig,
    compound_seq: List[str],
) -> Optional[Strategy]:
    """
    Given a fixed sequence of tyre compounds (one per stint), find the optimal
    lap at which to pit using bottom-up dynamic programming.

    State:  dp[i][l] = minimum race time using the first i stints,
                       ending exactly at lap l (DP lap index, 0-based).

    Transition:
        dp[i][l] = min over s in [i-1 .. l-1] of:
                     dp[i-1][s]
                   + pit_time_loss  (if i > 1)
                   + stint_time(compound_seq[i-1], s → l)

    Complexity: O(n_stints × L²)  — very fast for race-length L ≤ ~100.
    """
    n   = len(compound_seq)
    L   = config.total_laps
    INF = math.inf

    # dp[i][l] and prev[i][l] (predecessor lap for path reconstruction)
    dp   = [[INF] * (L + 1) for _ in range(n + 1)]
    prev = [[-1]  * (L + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(1, n + 1):
        compound  = config.compounds[compound_seq[i - 1]]
        pit_cost  = config.pit_time_loss if i > 1 else 0.0
        # end_lap must leave at least 1 lap for each remaining stint
        for end_lap in range(i, L - (n - i) + 1):
            for start_lap in range(i - 1, end_lap):
                if dp[i - 1][start_lap] is INF or dp[i - 1][start_lap] == INF:
                    continue
                num_laps   = end_lap - start_lap
                fuel_delta = _fuel_delta_for_stint(config, start_lap, num_laps)
                s_time     = compound.stint_time(num_laps, fuel_delta)
                cost       = dp[i - 1][start_lap] + pit_cost + s_time
                if cost < dp[i][end_lap]:
                    dp[i][end_lap]   = cost
                    prev[i][end_lap] = start_lap

    if dp[n][L] == INF:
        return None  # No valid split found

    # ── Reconstruct optimal stint boundaries ──────────────────────────────
    boundaries = [L]
    cur = L
    for i in range(n, 0, -1):
        p = prev[i][cur]
        boundaries.append(p)
        cur = p
    boundaries.reverse()  # [0, b1, b2, ..., L]  (DP indices)

    # ── Build Stint objects ────────────────────────────────────────────────
    stints: List[Stint] = []
    for i, cname in enumerate(compound_seq):
        compound       = config.compounds[cname]
        start_dp       = boundaries[i]
        end_dp         = boundaries[i + 1]
        num_laps       = end_dp - start_dp
        fuel_delta     = _fuel_delta_for_stint(config, start_dp, num_laps)
        s_time         = compound.stint_time(num_laps, fuel_delta)
        stints.append(Stint(
            compound  = cname,
            start_lap = start_dp + 1,  # convert to 1-indexed
            end_lap   = end_dp,
            num_laps  = num_laps,
            time      = s_time,
        ))

    return Strategy(
        stints       = stints,
        pit_stops    = n - 1,
        total_time   = dp[n][L],
        compound_seq = compound_seq,
    )


def _enumerate_sequences(config: RaceConfig, n_stops: int) -> List[List[str]]:
    """
    Generate all tyre-compound sequences for a given number of pit stops.
    Sequences that cannot possibly satisfy min_compounds are pruned early.
    """
    n_stints = n_stops + 1
    names    = list(config.compounds.keys())
    results: List[List[str]] = []

    def backtrack(seq: List[str], remaining: int) -> None:
        if remaining == 0:
            if len(set(seq)) >= config.min_compounds:
                results.append(seq[:])
            return
        for name in names:
            # Pruning: even if all remaining are different, can we hit min?
            potential = len(set(seq) | {name}) + remaining - 1
            if potential >= config.min_compounds:
                seq.append(name)
                backtrack(seq, remaining - 1)
                seq.pop()

    backtrack([], n_stints)
    return results


def run_optimiser(config: RaceConfig) -> List[Strategy]:
    """
    Main entry point for the optimiser.
    Iterates over all valid stop counts and compound sequences,
    runs DP for each, and returns strategies ranked by total time.
    """
    all_strategies: List[Strategy] = []

    for n_stops in range(0, config.max_pit_stops + 1):
        sequences = _enumerate_sequences(config, n_stops)
        for seq in sequences:
            strategy = _optimise_for_sequence(config, seq)
            if strategy is not None and strategy.is_valid(config):
                all_strategies.append(strategy)

    # Sort by total race time (ascending)
    all_strategies.sort(key=lambda s: s.total_time)
    return all_strategies


# ─────────────────────────────────────────────────────────────────────────────
#  REPORT FORMATTER
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(seconds: float) -> str:
    """Format seconds as M:SS.mmm."""
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m}:{s:06.3f}"


def _safety_car_note(config: RaceConfig, best: Strategy) -> str:
    """
    Heuristic expected-value note: a safety car compresses gaps and often
    makes one-stop strategies relatively more attractive.
    """
    p   = config.safety_car_prob
    sc  = p * 15.0      # average time lost/saved under safety car
    msg = (
        f"  Safety car probability : {p*100:.0f}%   "
        f"(expected gap neutralisation ~{sc:.1f}s)\n"
        f"  Under SC, strategies with later first stops gain the most."
    )
    return msg


def write_output(
    filepath:   str,
    config:     RaceConfig,
    strategies: List[Strategy],
    elapsed:    float,
) -> None:
    """Write the full race-strategy report to `filepath` and echo to stdout."""
    TOP_N = min(8, len(strategies))
    SEP   = "═" * 72
    THIN  = "─" * 72

    lines: List[str] = [
        SEP,
        "  MOTORSPORT RACE STRATEGY OPTIMIZER — RESULTS",
        SEP,
        f"  Track          : {config.track_name}",
        f"  Total laps     : {config.total_laps}",
        f"  Pit time loss  : {config.pit_time_loss:.1f}s",
        f"  Fuel burn      : {config.fuel_burn_per_lap:.2f} kg/lap  "
          f"(effect: {config.fuel_load_effect:.3f} s/kg)",
        f"  Min compounds  : {config.min_compounds}  |  Max stops: {config.max_pit_stops}",
        f"  Solver version : {VERSION}",
        f"  Strategies     : {len(strategies)} evaluated in {elapsed:.4f}s",
        "",
    ]

    if not strategies:
        lines.append("  [!] No valid strategies found. Check input constraints.")
        lines += ["", SEP]
    else:
        best = strategies[0]

        # ── Optimal strategy ──────────────────────────────────────────────
        lines += [
            f"  ★  OPTIMAL STRATEGY",
            THIN,
            f"  Compound sequence : {' → '.join(best.compound_seq)}",
            f"  Total race time   : {_fmt(best.total_time)}  ({best.total_time:.3f} s)",
            f"  Pit stops         : {best.pit_stops}",
            f"  Distinct compounds: {len(best.compounds_used)}  "
              f"({', '.join(sorted(best.compounds_used))})",
            "",
            "  Stint breakdown:",
            f"    {'#':<4} {'Compound':<10} {'Laps':>6}  {'From':>5}  {'To':>4}  {'Stint time':>12}",
            f"    {'─'*4} {'─'*10} {'─'*6}  {'─'*5}  {'─'*4}  {'─'*12}",
        ]
        for idx, stint in enumerate(best.stints, 1):
            lines.append(
                f"    {idx:<4} {stint.compound:<10} {stint.num_laps:>6}  "
                f"Lap {stint.start_lap:>2}  → {stint.end_lap:<3}  "
                f"{_fmt(stint.time):>12}"
            )

        # Pit-stop lap summary
        pit_laps = [s.end_lap for s in best.stints[:-1]]
        if pit_laps:
            lines += ["", f"  Pit in on lap(s)  : {', '.join(str(l) for l in pit_laps)}"]

        # ── Safety car note ───────────────────────────────────────────────
        lines += ["", THIN, "  SAFETY CAR ANALYSIS", THIN, _safety_car_note(config, best), ""]

        # ── Top-N table ───────────────────────────────────────────────────
        lines += [THIN, f"  TOP {TOP_N} STRATEGIES", THIN]
        header = (
            f"  {'Rank':<5} {'Compound sequence':<38} "
            f"{'Total time':>12}  {'Gap':>8}  {'Stops':>5}"
        )
        lines.append(header)
        lines.append(f"  {'─'*5} {'─'*38} {'─'*12}  {'─'*8}  {'─'*5}")

        for rank, strat in enumerate(strategies[:TOP_N], 1):
            gap = strat.total_time - best.total_time
            seq = " → ".join(strat.compound_seq)
            lines.append(
                f"  #{rank:<4} {seq:<38} "
                f"{_fmt(strat.total_time):>12}  "
                f"{'+' if rank > 1 else ' '}{gap:>7.3f}s  "
                f"{'  ' + str(strat.pit_stops) + (' stop' if strat.pit_stops == 1 else ' stops'):>7}"
            )

        # ── Compound reference card ───────────────────────────────────────
        lines += [
            "", THIN,
            "  TYRE COMPOUND REFERENCE",
            THIN,
            f"  {'Name':<10} {'Base time':>12} {'Deg rate':>10} "
              f"{'Deg exp':>8} {'Cliff lap':>10} {'Cliff pen':>10}",
            f"  {'─'*10} {'─'*12} {'─'*10} {'─'*8} {'─'*10} {'─'*10}",
        ]
        for cname, cmp in config.compounds.items():
            lines.append(
                f"  {cname:<10} {_fmt(cmp.base_lap_time):>12} "
                f"{cmp.deg_rate:>9.4f}s {cmp.deg_exponent:>8.2f} "
                f"  Lap {cmp.max_laps:<5} {cmp.cliff_penalty:>8.2f}s"
            )

        # ── Lap-time preview for optimal stints ───────────────────────────
        lines += [
            "", THIN,
            "  LAP-TIME DEGRADATION PREVIEW  (Optimal stints, no fuel effect)",
            THIN,
        ]
        PREVIEW_AGES = [0, 5, 10, 15, 20, 25, 30]
        header_ages  = "  " + f"{'Compound':<10}" + "".join(f"  Lap+{a:<2}" for a in PREVIEW_AGES)
        lines.append(header_ages)
        lines.append("  " + "─" * (10 + 9 * len(PREVIEW_AGES)))
        seen = set()
        for stint in best.stints:
            if stint.compound in seen:
                continue
            seen.add(stint.compound)
            cmp  = config.compounds[stint.compound]
            row  = f"  {stint.compound:<10}"
            for age in PREVIEW_AGES:
                lt   = cmp.lap_time(age)
                row += f"  {_fmt(lt)}"
            lines.append(row)

    # ── Footer ────────────────────────────────────────────────────────────
    lines += ["", SEP, "  End of Report", SEP, ""]

    report = "\n".join(lines)

    with open(filepath, "w", encoding="utf-8") as fh:
        fh.write(report)

    print(report)


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    input_file  = sys.argv[1] if len(sys.argv) > 1 else "input.txt"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "output.txt"

    print(f"\n{'═'*60}")
    print(f"  Race Strategy Optimizer  v{VERSION}")
    print(f"{'═'*60}")
    print(f"  Input   : {input_file}")
    print(f"  Output  : {output_file}")
    print()

    try:
        config = parse_input(input_file)
    except FileNotFoundError:
        print(f"[ERROR] Input file not found: '{input_file}'")
        sys.exit(1)
    except ValueError as exc:
        print(f"[ERROR] Could not parse input: {exc}")
        sys.exit(1)

    print(f"  Track   : {config.track_name}")
    print(f"  Laps    : {config.total_laps}")
    print(f"  Tyres   : {list(config.compounds.keys())}")
    print(f"  Running optimiser …\n")

    t0         = time.perf_counter()
    strategies = run_optimiser(config)
    elapsed    = time.perf_counter() - t0

    print(f"  Done in {elapsed:.4f}s — {len(strategies)} valid strategies found.\n")

    write_output(output_file, config, strategies, elapsed)

    print(f"\n[✓] Report saved to '{output_file}'")


if __name__ == "__main__":
    main()
