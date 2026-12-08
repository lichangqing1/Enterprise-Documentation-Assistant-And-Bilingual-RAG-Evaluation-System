"""Compare Step 2 source changes with the frozen Step 1 baseline in isolation."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from xml.etree import ElementTree

from run_baseline import (
    FIXTURE, FROZEN, HERE, ROOT, git, sha256, summarize, write_json,
)


CHANGED_PATHS = ("src/rag_pipeline.py", "tests/test_rag_pipeline.py", "tests/test_grounded_llm.py")
BENCHMARKS = {
    "main": ("run_evaluation.py", "evaluation_results.csv", "overall_pass"),
    "challenge": ("run_challenge_evaluation.py", "challenge_evaluation_results.csv", "overall_pass"),
    "legacy_security": ("run_security_evaluation.py", "security_evaluation_results.csv", "overall_pass"),
    "enterprise_safety": ("run_enterprise_safety_evaluation.py", "enterprise_safety_evaluation_results.csv", "passed"),
}


def run_command(args, snapshot, env, output, name):
    result = subprocess.run([sys.executable, "-B", *args], cwd=snapshot, env=env,
                            capture_output=True, text=True)
    log = (result.stdout + result.stderr).replace(str(snapshot), "<snapshot>").replace(str(ROOT), "<repo>")
    (output / f"{name}.txt").write_text(log, encoding="utf-8")
    print(f"{output.name} {name}: exit {result.returncode}", flush=True)
    return result.returncode, log


def replay(side, snapshot, output, baseline, patch_files, env):
    output.mkdir()
    with tarfile.open(fileobj=io.BytesIO(git("archive", baseline))) as archive:
        archive.extractall(snapshot, filter="data")
    if side == "after":
        for name, contents in patch_files.items():
            (snapshot / name).write_bytes(contents)
    worker = [str(HERE / "run_baseline.py"), "--worker", str(snapshot)]
    replay_exit, _ = run_command(worker, snapshot, env, output, "specialized")
    if replay_exit:
        raise RuntimeError(f"{side} specialized worker failed; see {output / 'specialized.txt'}")
    rows = json.loads((snapshot / "result.json").read_text())
    fixture = json.loads(FIXTURE.read_text())
    write_json(output / "specialized_results.json", rows)
    write_json(output / "specialized_metrics.json", summarize(fixture, rows))

    pytest_exit, _ = run_command(
        ["-m", "pytest", "-p", "no:cacheprovider", "-q", "--junitxml=pytest.xml", "tests"],
        snapshot, env, output, "pytest",
    )
    pytest_cases = {}
    if (snapshot / "pytest.xml").is_file():
        for item in ElementTree.parse(snapshot / "pytest.xml").iter("testcase"):
            label = next((t for t in ("failure", "error", "skipped") if item.find(t) is not None), "passed")
            pytest_cases[f"{item.attrib['classname']}::{item.attrib['name']}"] = label

    suites = {}
    # The snapshots contain historical CSVs. Compare only newly emitted outputs.
    for _, filename, _ in BENCHMARKS.values():
        (snapshot / "results" / filename).unlink(missing_ok=True)
    (snapshot / "results/summary_report.csv").unlink(missing_ok=True)
    for suite, (script, filename, pass_field) in BENCHMARKS.items():
        exit_code, _ = run_command([f"scripts/{script}"], snapshot, env, output, suite)
        cases = []
        result_path = snapshot / "results" / filename
        if exit_code == 0 and result_path.is_file():
            with result_path.open(encoding="utf-8", newline="") as stream:
                cases = [
                    {"id": row.get("test_id") or f"{suite}-{i:03}", "question": row["question"],
                     "passed": row[pass_field].lower() in {"1", "true"}}
                    for i, row in enumerate(csv.DictReader(stream), start=1)
                ]
        suites[suite] = {"exit": exit_code, "total": len(cases),
                         "passed": sum(case["passed"] for case in cases), "cases": cases}
    gate_exit, gate_log = run_command(
        ["scripts/run_regression_checks.py"], snapshot, env, output, "gates"
    )
    return rows, {
        "pytest": {"exit": pytest_exit, "counts": {s: list(pytest_cases.values()).count(s)
                   for s in ("passed", "failure", "error", "skipped")}, "cases": pytest_cases},
        "benchmarks": suites,
        "gates": {"exit": gate_exit, "passed": sum(line.startswith("PASS ") for line in gate_log.splitlines()),
                  "failed": sum(line.startswith("FAIL ") for line in gate_log.splitlines())},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    fixture = json.loads(FIXTURE.read_text())
    original = json.loads((HERE / "manifest.json").read_text())
    for name, expected in original["sha256"].items():
        assert sha256((HERE / name).read_bytes()) == expected, f"Frozen input or runner changed: {name}"
    patch_files = {name: (ROOT / name).read_bytes() for name in CHANGED_PATHS}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "OPENAI_", "PYTEST_"))
           and k not in {"PYTHONPATH", "PYTHONHOME"}}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Saving comparison to {output}", flush=True)
    with tempfile.TemporaryDirectory(prefix="rag-quality-comparison-") as temp:
        before, before_regression = replay(
            "before", Path(temp) / "before", output / "before", fixture["commit"], patch_files, env
        )
        after, after_regression = replay(
            "after", Path(temp) / "after", output / "after", fixture["commit"], patch_files, env
        )
    assert before == json.loads((HERE / "results.json").read_text()), "Replayed Before differs from saved baseline"
    pairs = []
    for old, new in zip(before, after, strict=True):
        assert (old["id"], old["mode"]) == (new["id"], new["mode"])
        pairs.append({"id": old["id"], "mode": old["mode"], "before": old["status"], "after": new["status"],
                      "same_evidence": old.get("evidence") == new.get("evidence")})
    write_json(output / "comparison.json", {
        "baseline": fixture["commit"], "input_hashes": original["sha256"],
        "candidate_file_hashes": {name: sha256(raw) for name, raw in patch_files.items()},
        "candidate_diff_sha256": sha256(git("diff", fixture["commit"], "--", *CHANGED_PATHS)),
        "pairs": pairs, "before_regression": before_regression, "after_regression": after_regression,
    })
    print("Before matches the original baseline.", flush=True)
    print("Fixed:", [(p["id"], p["mode"]) for p in pairs if p["before"] == "FAIL" and p["after"] == "PASS"])
    print("Regressed:", [(p["id"], p["mode"]) for p in pairs if p["before"] == "PASS" and p["after"] != "PASS"])


if __name__ == "__main__":
    main()
