#!/usr/bin/env python3
"""
Run one revised B5G secure-slicing AMPL/CPLEX case.

By: Sameer Ali | Contact: sameer43786@gmail.com

Production fixes:
1. Decimal-containing experiment names are preserved exactly.
2. CPLEX suffixes are accessed through the correct AMPL entities.
3. Solver return code is retained independently of solve_result.
4. Security/performance metrics are always parsed before statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from common import (
    jain_index,
    load_json,
    dump_json,
    safe_div,
    theoretical_model_size,
)


RESULT_RE = re.compile(r"^RESULT_([A-Z0-9_]+)\t(.*)$")

USER_RE = re.compile(
    r"^USER_METRIC\t"
    r"([^\t]+)\t"
    r"([^\t]+)\t"
    r"([^\t]+)\t"
    r"([^\t]+)\t"
    r"([^\t]+)\t"
    r"([^\t]+)$"
)


def append_ext(path: Path, extension: str) -> Path:
    """
    Append an extension without treating decimal experiment parameters
    such as 'frac0.20' as an existing file suffix.

    Example:
      E2_frac0.20_seed1001_BASE_AMPL
        ->
      E2_frac0.20_seed1001_BASE_AMPL.json
    """
    return Path(str(path) + extension)


def resolve_ampl(explicit=None):
    if explicit:
        return explicit

    candidates = [os.environ.get("AMPL_BIN", "")]

    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate

    from shutil import which

    candidate = which("ampl")

    if candidate:
        return candidate

    raise FileNotFoundError(
        "AMPL executable not found. "
        "Set AMPL_BIN or add AMPL to PATH."
    )


def make_run(
    model_path,
    dat_path,
    time_limit,
    mip_gap,
    threads,
    seed,
    logfile,
):
    cplex_options = (
        f"lim:time={time_limit} "
        f"mip:gap={mip_gap} "
        f"mip:return_gap=3 "
        f"tech:threads={threads} "
        f"tech:seed={seed} "
        f"tech:timing=1 "
        f"tech:stats=3 "
        f"tech:outlev=1 "
        f"tech:logfile={logfile}"
    )

    return f'''
reset;

model "{model_path}";
data "{dat_path}";

# Explicit suffix declarations make the run file parser aware of
# solver-returned suffixes before the solve command executes.
suffix relmipgap OUT;
suffix absmipgap OUT;
suffix node_count OUT;
suffix time_setup OUT;
suffix time_solver OUT;
suffix simplex_iterations OUT;
suffix barrier_iterations OUT;

option solver cplex;

option cplex_options '{cplex_options}';

solve;

# -----------------------------------------------------------------
# Core solve information
# -----------------------------------------------------------------

printf "RESULT_SOLVE_RESULT\\t%s\\n", solve_result;
printf "RESULT_SOLVE_RESULT_NUM\\t%d\\n", solve_result_num;
printf "RESULT_OBJECTIVE\\t%.12g\\n", Total_Secure_Utility;
printf "RESULT_SOLVER_WALL_TIME\\t%.12g\\n", _solve_elapsed_time;

# -----------------------------------------------------------------
# Security/performance metrics
# -----------------------------------------------------------------

printf "RESULT_TOTAL_ALLOC\\t%.0f\\n",
    sum {{u in USERS, s in SLICES, r in RESOURCES}}
        w[u,s,r];

printf "RESULT_MALICIOUS_ALLOC\\t%.0f\\n",
    sum {{u in USERS, s in SLICES, r in RESOURCES}}
        malicious[u] * w[u,s,r];

printf "RESULT_ATTACK_TARGET_ALLOC\\t%.0f\\n",
    sum {{u in USERS, s in SLICES, r in RESOURCES}}
        attack_target[u,s,r] * w[u,s,r];

printf "RESULT_ATTACK_TARGET_REQUESTS\\t%.0f\\n",
    sum {{u in USERS, s in SLICES, r in RESOURCES}}
        attack_target[u,s,r];

printf "RESULT_RISKY_ALLOC\\t%.0f\\n",
    sum {{u in USERS, s in SLICES, r in RESOURCES}}
        risk_flag[u] * w[u,s,r];

printf "RESULT_DETECTED_CONFLICTS\\t%.0f\\n",
    sum {{s in SLICES, r in RESOURCES}}
        z[s,r];

printf "RESULT_RISKY_GRANTS\\t%.0f\\n",
    sum {{u in USERS}}
        y[u];

printf "RESULT_SLA_SHORTFALL\\t%.12g\\n",
    sum {{u in USERS, s in SLICES}}
        sla_shortfall[u,s];

printf "RESULT_TOTAL_DEMAND\\t%.0f\\n",
    sum {{u in USERS, s in SLICES}}
        demand[u,s];

printf "RESULT_LEGIT_DEMAND\\t%.0f\\n",
    sum {{u in USERS, s in SLICES}}
        (1-malicious[u]) * demand[u,s];

printf "RESULT_LEGIT_ALLOC\\t%.0f\\n",
    sum {{u in USERS, s in SLICES, r in RESOURCES}}
        (1-malicious[u]) * w[u,s,r];

# -----------------------------------------------------------------
# CPLEX MIP / timing statistics
#
# relmipgap and absmipgap are OBJECTIVE suffixes.
# timing/node/iteration values are PROBLEM suffixes.
# The default AMPL problem is named Initial.
# -----------------------------------------------------------------

printf "RESULT_REL_MIP_GAP\\t%.12g\\n",
    Total_Secure_Utility.relmipgap;

printf "RESULT_ABS_MIP_GAP\\t%.12g\\n",
    Total_Secure_Utility.absmipgap;

printf "RESULT_NODE_COUNT\\t%.0f\\n",
    Initial.node_count;

printf "RESULT_TIME_SETUP\\t%.12g\\n",
    Initial.time_setup;

printf "RESULT_TIME_SOLVER\\t%.12g\\n",
    Initial.time_solver;

printf "RESULT_SIMPLEX_ITERATIONS\\t%.0f\\n",
    Initial.simplex_iterations;

printf "RESULT_BARRIER_ITERATIONS\\t%.0f\\n",
    Initial.barrier_iterations;

# -----------------------------------------------------------------
# Per-user audit data
# -----------------------------------------------------------------

printf {{u in USERS}}
    "USER_METRIC\\t%s\\t%d\\t%.10f\\t%d\\t%.0f\\t%.0f\\n",
    u,
    malicious[u],
    risk_score[u],
    risk_flag[u],
    sum {{s in SLICES, r in RESOURCES}} w[u,s,r],
    sum {{s in SLICES}} demand[u,s];

quit;
'''


def parse_output(text):
    result = {}
    per_user = []

    for line in text.splitlines():
        stripped = line.strip()

        match = RESULT_RE.match(stripped)

        if match:
            result[match.group(1).lower()] = match.group(2).strip()
            continue

        match = USER_RE.match(stripped)

        if match:
            per_user.append(
                {
                    "user": match.group(1),
                    "malicious": int(float(match.group(2))),
                    "risk_score": float(match.group(3)),
                    "risk_flag": int(float(match.group(4))),
                    "alloc": float(match.group(5)),
                    "demand": float(match.group(6)),
                }
            )

    return result, per_user


def coerce(value):
    try:
        return float(value)
    except Exception:
        return value


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True)
    parser.add_argument("--dat", required=True)
    parser.add_argument("--json", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--ampl")
    parser.add_argument("--time-limit", type=int, default=300)
    parser.add_argument("--mip-gap", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--solver-seed", type=int, default=1)

    args = parser.parse_args()

    ampl = resolve_ampl(args.ampl)

    model = Path(args.model).resolve()
    dat = Path(args.dat).resolve()
    json_input = Path(args.json).resolve()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # IMPORTANT:
    # out.name preserves embedded decimal points such as frac0.20.
    cplex_log = (
        log_dir / f"{out.name}.cplex.log"
    ).resolve()

    ampl_log = (
        log_dir / f"{out.name}.ampl.log"
    ).resolve()

    result_json = append_ext(out, ".json")
    result_csv = append_ext(out, ".csv")

    run_text = make_run(
        model,
        dat,
        args.time_limit,
        args.mip_gap,
        args.threads,
        args.solver_seed,
        cplex_log,
    )

    with tempfile.NamedTemporaryFile(
        "w",
        suffix=".run",
        delete=False,
        encoding="utf-8",
    ) as temporary:
        temporary.write(run_text)
        run_path = Path(temporary.name)

    start = time.perf_counter()

    process = subprocess.run(
        [ampl, str(run_path)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    python_wall_time = time.perf_counter() - start

    run_path.unlink(missing_ok=True)

    ampl_log.write_text(
        process.stdout,
        encoding="utf-8",
    )

    parsed, per_user = parse_output(process.stdout)

    instance = load_json(json_input)

    record = dict(instance["meta"])

    record.update(
        {
            key: coerce(value)
            for key, value in parsed.items()
        }
    )

    record["process_returncode"] = process.returncode
    record["python_wall_time"] = python_wall_time
    record["ampl_log"] = str(ampl_log)
    record["cplex_log"] = str(cplex_log)

    # ------------------------------------------------------------
    # Derived security/performance metrics
    # ------------------------------------------------------------

    attack_requests = float(
        record.get("attack_target_requests", 0) or 0
    )

    attack_alloc = float(
        record.get("attack_target_alloc", 0) or 0
    )

    legitimate_demand = float(
        record.get("legit_demand", 0) or 0
    )

    legitimate_alloc = float(
        record.get("legit_alloc", 0) or 0
    )

    record["attack_success_rate"] = safe_div(
        attack_alloc,
        attack_requests,
    )

    if math.isnan(record["attack_success_rate"]):
        record["containment_rate"] = float("nan")
    else:
        record["containment_rate"] = (
            1.0 - record["attack_success_rate"]
        )

    record["legitimate_satisfaction"] = safe_div(
        legitimate_alloc,
        legitimate_demand,
    )

    benign_allocations = [
        row["alloc"]
        for row in per_user
        if row["malicious"] == 0
    ]

    record["jain_fairness_legitimate_alloc"] = (
        jain_index(benign_allocations)
    )

    # ------------------------------------------------------------
    # Risk-classification metrics
    # ------------------------------------------------------------

    if per_user:
        tp = sum(
            1
            for row in per_user
            if row["malicious"] == 1
            and row["risk_flag"] == 1
        )

        fp = sum(
            1
            for row in per_user
            if row["malicious"] == 0
            and row["risk_flag"] == 1
        )

        fn = sum(
            1
            for row in per_user
            if row["malicious"] == 1
            and row["risk_flag"] == 0
        )

        tn = sum(
            1
            for row in per_user
            if row["malicious"] == 0
            and row["risk_flag"] == 0
        )

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        fpr = safe_div(fp, fp + tn)

        if (
            not math.isnan(precision)
            and not math.isnan(recall)
            and precision + recall > 0
        ):
            f1 = (
                2.0
                * precision
                * recall
                / (precision + recall)
            )
        else:
            f1 = float("nan")

        record.update(
            {
                "risk_tp": tp,
                "risk_fp": fp,
                "risk_fn": fn,
                "risk_tn": tn,
                "risk_precision": precision,
                "risk_recall": recall,
                "risk_f1": f1,
                "risk_fpr": fpr,
            }
        )

    n_users = len(instance["USERS"])
    n_slices = len(instance["SLICES"])
    n_resources = len(instance["RESOURCES"])

    record.update(
        theoretical_model_size(
            n_users,
            n_slices,
            n_resources,
        )
    )

    dump_json(
        {
            "summary": record,
            "per_user": per_user,
        },
        result_json,
    )

    with result_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(record.keys()),
        )

        writer.writeheader()
        writer.writerow(record)

    print(
        json.dumps(
            record,
            indent=2,
            sort_keys=True,
            default=str,
        )
    )

    # Fail the calling campaign when AMPL itself encountered an error.
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
