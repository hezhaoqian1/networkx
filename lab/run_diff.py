"""CLI runner for NetworkX differential-testing and oracle suites."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

from lab.generators import (
    GraphCase,
    generate_components_topo_cases,
    generate_connectivity_cuts_cases,
    generate_matching_cases,
    generate_max_flow_cases,
    generate_min_cost_flow_cases,
    generate_mst_cases,
    generate_shortest_path_cases,
)
from lab.oracles import (
    OracleDiscrepancy,
    check_components_topo,
    check_connectivity_cuts,
    check_matching,
    check_max_flow,
    check_min_cost_flow,
    check_mst,
    check_shortest_paths,
    format_graph_spec,
)
from lab.suite_centrality_link import (
    check_centrality_link,
    generate_centrality_link_cases,
)
from lab.suite_dist_comm_cycles import (
    check_dist_cluster_comm,
    generate_dist_cluster_comm_cases,
)
from lab.suite_hardened_algo_combo import (
    check_hardened_algo_combo,
    generate_hardened_algo_combo_cases,
)
from lab.suite_hardened_flow_match_cycles import (
    check_hardened_flow_match_cycles,
    generate_hardened_flow_match_cycles_cases,
)
from lab.suite_hardened_matrix_iso import (
    check_hardened_matrix_iso,
    generate_hardened_matrix_iso_cases,
)

CaseGenerator = Callable[[int, int], list[GraphCase]]
CaseChecker = Callable[[GraphCase], list[OracleDiscrepancy]]

SUITES: dict[str, tuple[CaseGenerator, CaseChecker]] = {
    "shortest_paths": (generate_shortest_path_cases, check_shortest_paths),
    "max_flow": (generate_max_flow_cases, check_max_flow),
    "mst": (generate_mst_cases, check_mst),
    "matching": (generate_matching_cases, check_matching),
    "components_topo": (generate_components_topo_cases, check_components_topo),
    "min_cost_flow": (generate_min_cost_flow_cases, check_min_cost_flow),
    "connectivity_cuts": (generate_connectivity_cuts_cases, check_connectivity_cuts),
    "centrality_link": (generate_centrality_link_cases, check_centrality_link),
    "dist_cluster_comm_cycles": (
        generate_dist_cluster_comm_cases,
        check_dist_cluster_comm,
    ),
    "hardened_matrix_iso": (
        generate_hardened_matrix_iso_cases,
        check_hardened_matrix_iso,
    ),
    "hardened_algo_combo": (
        generate_hardened_algo_combo_cases,
        check_hardened_algo_combo,
    ),
    "hardened_flow_match_cycles": (
        generate_hardened_flow_match_cycles_cases,
        check_hardened_flow_match_cycles,
    ),
}


@dataclass
class SuiteResult:
    """Summary of a single differential-testing suite execution."""

    suite: str
    seed: int
    cases_run: int
    elapsed_s: float
    discrepancies: list[OracleDiscrepancy]


def run_suite(
    suite: str,
    *,
    seed: int = 42,
    cases: int = 50,
    max_failures: int = 5,
) -> SuiteResult:
    """Execute one named oracle suite and return its ``SuiteResult``."""
    if suite not in SUITES:
        raise ValueError(f"Unknown suite {suite!r}. Choose from: {', '.join(SUITES)}")
    gen_fn, check_fn = SUITES[suite]
    t0 = time.perf_counter()
    graph_cases = gen_fn(seed, cases)
    discrepancies: list[OracleDiscrepancy] = []
    cases_run = 0

    for case in graph_cases:
        cases_run += 1
        try:
            found = check_fn(case)
        except Exception as exc:
            found = [
                OracleDiscrepancy(
                    suite=case.suite,
                    seed=case.seed,
                    case_index=case.case_index,
                    check="unexpected_exception",
                    graph_spec=format_graph_spec(case),
                    expected="no exception",
                    actual=f"{type(exc).__name__}: {exc}",
                    repro_hint=(
                        f"python -m lab.run_diff --suite {case.suite} "
                        f"--seed {case.seed} --cases {case.case_index + 1}"
                    ),
                )
            ]
        if found:
            discrepancies.extend(found)
            if max_failures > 0 and len(discrepancies) >= max_failures:
                break

    elapsed = time.perf_counter() - t0
    return SuiteResult(
        suite=suite,
        seed=seed,
        cases_run=cases_run,
        elapsed_s=elapsed,
        discrepancies=discrepancies,
    )


def _format_discrepancy(d: OracleDiscrepancy) -> str:
    return (
        f"FAIL [{d.suite}] seed={d.seed} case={d.case_index} check={d.check}\n"
        f"  graph   : {d.graph_spec}\n"
        f"  expected: {d.expected}\n"
        f"  actual  : {d.actual}\n"
        f"  repro   : {d.repro_hint}"
    )


def _resolve_suites(requested: list[str]) -> list[str]:
    names: list[str] = []
    for item in requested:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            if part == "all":
                for s in SUITES:
                    if s not in names:
                        names.append(s)
            elif part in SUITES:
                if part not in names:
                    names.append(part)
            else:
                raise SystemExit(
                    f"Unknown suite {part!r}. Valid choices: all, {', '.join(SUITES)}"
                )
    return names


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; exits non-zero if any discrepancy is detected."""
    parser = argparse.ArgumentParser(
        prog="python -m lab.run_diff",
        description="Run NetworkX differential-testing and oracle suites.",
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        default=["all"],
        help=f"Suite(s) to run: all or subset of {', '.join(SUITES)} (default: all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed for deterministic graph generation (default: 42).",
    )
    parser.add_argument(
        "--cases",
        type=int,
        default=50,
        help="Number of test cases per suite (default: 50).",
    )
    parser.add_argument(
        "--max-failures",
        type=int,
        default=5,
        help="Stop a suite after this many discrepancies; 0 for unlimited (default: 5).",
    )
    args = parser.parse_args(argv)
    selected = _resolve_suites(args.suite)

    total_cases = 0
    total_failures = 0
    t_all = time.perf_counter()

    for suite_name in selected:
        res = run_suite(
            suite_name,
            seed=args.seed,
            cases=args.cases,
            max_failures=args.max_failures,
        )
        total_cases += res.cases_run
        total_failures += len(res.discrepancies)
        status = "PASS" if not res.discrepancies else f"FAIL ({len(res.discrepancies)})"
        print(
            f"[{suite_name:24s}] {status:10s} "
            f"cases={res.cases_run:<5d} seed={res.seed} time={res.elapsed_s:.3f}s"
        )
        for disc in res.discrepancies:
            print(_format_discrepancy(disc))

    total_time = time.perf_counter() - t_all
    print(
        f"Summary: suites={len(selected)} cases={total_cases} "
        f"discrepancies={total_failures} time={total_time:.3f}s"
    )
    return 1 if total_failures else 0


if __name__ == "__main__":
    sys.exit(main())
