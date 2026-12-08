"""Compare identical fixed chunks on the historical, Step 2, and current code."""

import argparse
from difflib import unified_diff
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_comparison import CHANGED_PATHS
from run_baseline import ROOT, git, sha256, write_json


def worker(snapshot, inputs):
    sys.path.insert(0, str(snapshot))
    from src.rag_pipeline import SimpleRAGPipeline

    rows = []
    for case in inputs["cases"]:
        chunks = [{"source": inputs["source"], "text": case["text"],
                   "similarity_score": inputs["similarity_score"]}]
        answer = SimpleRAGPipeline(None).generate_answer(case["question"], chunks)
        refused = answer.startswith("I could not find enough information ")
        expected = case.get("expected")
        if expected is None:
            expected = SimpleRAGPipeline._safe_no_answer(case["expected_refusal_reason"])
        rows.append({"id": case["id"], "question": case["question"], "chunks": chunks,
                     "expected": expected, "actual": answer, "refused": refused,
                     "citations": answer.rsplit(" Source: ", 1)[1].rstrip(".").split(", ")
                     if " Source: " in answer else [], "status": "PASS" if answer == expected else "FAIL"})
    print(json.dumps(rows, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    probe_bytes = (HERE / "probes.json").read_bytes()
    inputs = json.loads(probe_bytes)
    if args.worker:
        worker(args.worker, inputs)
        return
    if not args.output:
        parser.error("--output is required")

    step2 = HERE.parent / "step2"
    previous = json.loads((step2 / "comparison.json").read_text(encoding="utf-8"))
    previous_diff = (step2 / "changes.diff").read_bytes()
    baseline = previous["baseline"]
    candidate = {p: (ROOT / p).read_bytes() for p in CHANGED_PATHS}
    if sha256(previous_diff) != previous["candidate_diff_sha256"]:
        raise RuntimeError("Step 2 diff does not match its saved hash")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "OPENAI_", "PYTEST_"))
           and k not in {"PYTHONPATH", "PYTHONHOME"}}
    env.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    runs = {}
    with tempfile.TemporaryDirectory(prefix="rag-quality-probes-") as tmp:
        snapshot = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(git("archive", baseline))) as archive:
            archive.extractall(snapshot, filter="data")
        for side in ("original_baseline", "step2_before", "step2_1_after"):
            if side == "step2_before":
                subprocess.run(["git", "apply", "-p1", "-"], input=previous_diff,
                               cwd=snapshot, check=True)
                for name, expected in previous["candidate_file_hashes"].items():
                    if sha256((snapshot / name).read_bytes()) != expected:
                        raise RuntimeError(f"Step 2 snapshot hash mismatch: {name}")
                incremental_diff = "".join(
                    "".join(unified_diff((snapshot / p).read_text(encoding="utf-8").splitlines(keepends=True),
                                         candidate[p].decode().splitlines(keepends=True),
                                         fromfile=f"a/{p}", tofile=f"b/{p}"))
                    for p in CHANGED_PATHS
                )
            elif side == "step2_1_after":
                for name, data in candidate.items():
                    (snapshot / name).write_bytes(data)
            result = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(snapshot)],
                cwd=snapshot, env=env, capture_output=True, text=True,
            )
            if result.returncode:
                raise RuntimeError(f"{side} worker exit {result.returncode}: {result.stderr}")
            runs[side] = {"exit": result.returncode, "results": json.loads(result.stdout)}

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "changes.diff").write_text(incremental_diff, encoding="utf-8")
    historical = {row["id"]: row["status"] for row in runs["original_baseline"]["results"]}
    write_json(args.output / "results.json", {
        "original_baseline_sha": baseline, "step2_diff_sha256": sha256(previous_diff),
        "python": platform.python_version(), "probe_input_sha256": sha256(probe_bytes),
        "step2_1_file_hashes": {name: sha256(data) for name, data in candidate.items()},
        "incremental_diff_sha256": sha256(incremental_diff.encode()),
        "historical_controls_match": all(historical[case["id"]] == "PASS"
                                         for case in inputs["cases"] if case.get("historical_control")),
        "runs": runs,
    })
    for side, run in runs.items():
        print(f"{side}: {sum(r['status'] == 'PASS' for r in run['results'])}/{len(inputs['cases'])}")


if __name__ == "__main__":
    main()
