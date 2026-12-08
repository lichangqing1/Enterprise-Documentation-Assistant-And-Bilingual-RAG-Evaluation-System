"""Replay pinned Git snapshots with a shared fixture and external oracle."""

import csv
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import traceback
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = HERE / "fixtures.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def corpus_inputs(fixtures):
    commit = fixtures["corpus_commit"]
    paths = git("ls-tree", "-r", "--name-only", commit, "data/documents").decode().splitlines()
    legacy = {Path(path).name: git("show", f"{commit}:{path}").decode() for path in paths if path.endswith(".md")}
    return {
        "legacy": legacy,
        "synthetic_warranty": {**legacy, "warranty_policy.md": fixtures["two_year_policy"]},
        "enterprise": {"policy.md": fixtures["access_policy"]},
    }


def statuses(sample, row):
    observed = row["observed"]
    if observed in {"environment_error", "runtime_error"}:
        return observed, row["detail"]
    checks = []
    if observed != sample["expected"]:
        checks.append(f"expected {sample['expected']}, observed {observed}")
    if sample["experiment"] == "B" and row["mode"] == "mock_e2e" and row["provider_calls"] != 1:
        checks.append("expected exactly one mock call")
    if sample["expected"] == observed == "accepted":
        for phrase in sample["required_phrases"]:
            if phrase.casefold() not in row["answer"].casefold():
                checks.append(f"missing fact or condition: {phrase}")
        if row["expected_source"] not in row["citations"]:
            checks.append("missing expected citation")
    if sample["expected"] == observed == "refused" and row["citations"]:
        checks.append("refusal contains citations")
    return ("assertion_failed", " | ".join(checks)) if checks else ("passed", "")


def extractive(sample, mode, docs, settings):
    from src.rag_pipeline import SimpleRAGPipeline
    from src.retrieval import build_vector_store
    from src.text_splitter import create_chunks

    source = "warranty_policy.md"
    if mode == "fixed_evidence":
        chunks = [{"text": docs[source], "source": source, "chunk_id": source + "_fixed", "similarity_score": 1.0}]
        answer = SimpleRAGPipeline(None).generate_answer(sample["question"], chunks)
    else:
        documents = [{"source": name, "text": body} for name, body in sorted(docs.items())]
        chunks = create_chunks(documents, chunk_size=settings["chunk_size"], overlap=settings["overlap"])
        store = build_vector_store(retrieval_mode="hybrid", semantic_backend=settings["semantic_backend"])
        store.build_index(chunks)
        result = SimpleRAGPipeline(store, top_k=settings["top_k"]).ask(sample["question"])
        answer, chunks = result["answer"], result["retrieved_chunks"]
    cited = re.search(r" Source: (.+)\.$", answer)
    observed = "refused" if answer.startswith("I could not find enough information") else "accepted" if answer.strip() else "empty_answer"
    return dict(observed=observed, answer=answer, citations=cited.group(1).split(", ") if cited else [],
                evidence=chunks, expected_source=source)


class ReplayClient:
    def __init__(self, answer, source):
        self.payload = {"supported": True, "answer": answer, "citations": [source]}
        self.calls = 0

    def complete_json(self, prompt):
        self.calls += 1
        return self.payload.copy()


def permissions(sample, mode, docs, settings, snapshot):
    from src import grounded_llm
    from src.document_manager import add_enterprise_document, reindex_enterprise_documents

    source = "policy.md"
    answer = sample["mock_answer"]
    client = ReplayClient(answer, source)
    citations = []
    chunks = [{"source": source, "chunk_id": source + "_fixed", "text": docs[source]}]
    references = []
    detail = ""
    try:
        if mode == "fixed_evidence":
            references = grounded_llm._validate_answer_facts(answer, [source], chunks)
            citations = [source]
            observed = "accepted"
        else:
            collection = snapshot / "replay" / sample["id"]
            add_enterprise_document(source, docs[source], collection)
            index_args = {key: val for key, val in settings.items() if key != "top_k"}
            index = reindex_enterprise_documents(collection, **index_args)
            # Preserve evidence for a response rejected by the validator as well.
            chunks = grounded_llm.SimpleRAGPipeline(index.vector_store, top_k=settings["top_k"]).retrieve(sample["question"])
            result = grounded_llm.ask_grounded_llm_question(
                sample["question"], index, collection, client=client, **settings
            )
            observed = {"insufficient_evidence": "refused", "answered": "accepted"}.get(result["status"], result["status"])
            answer, citations = result["answer"], result["supporting_sources"]
            chunks, references = result["retrieved_chunks"], result.get("evidence_references", [])
    except grounded_llm.GroundedLLMResponseError as exc:
        detail = str(exc)
        observed = "contradiction_rejected" if "reverses an explicit permission or prohibition" in detail else "other_rejection"
        answer = ""
    return dict(observed=observed, answer=answer, citations=citations, evidence=chunks,
                references=references, detail=detail, expected_source=source, provider_calls=client.calls)


def worker(experiment, snapshot):
    snapshot = Path(snapshot).resolve()
    sys.path.insert(0, str(snapshot))
    payload = json.loads((snapshot / "replay-input.json").read_text())
    rows = []
    for sample in payload["samples"]:
        for mode in ("fixed_evidence", "local_e2e" if experiment == "A" else "mock_e2e"):
            settings = {**payload["settings"], "retrieval_mode": payload["retrieval_mode"]}
            documents = payload["corpora"][sample["corpus"]]
            row = dict(id=sample["id"], experiment=experiment, mode=mode, expected=sample["expected"],
                       observed="", answer="", citations=[], evidence=[], references=[], detail="", provider_calls=0,
                       expected_source="", sample_sha256=digest(canonical(sample)),
                       corpus_sha256=digest(canonical(documents)))
            try:
                result = (extractive(sample, mode, documents, settings) if experiment == "A"
                          else permissions(sample, mode, documents, settings, snapshot))
                row.update(result)
            except (ImportError, OSError) as exc:
                row.update(observed="environment_error", detail=f"{type(exc).__name__}: {exc}")
            except Exception as exc:
                row.update(observed="runtime_error", detail=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
            row["status"], row["assertion_detail"] = statuses(sample, row)
            rows.append(row)
    (snapshot / "replay-output.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calculate_metrics(rows):
    measures = {
        "FAR": ({"refused", "contradiction_rejected"}, {"accepted"}),
        "FRR": ({"accepted"}, {"refused", "contradiction_rejected", "other_rejection"}),
        "contradiction_block": ({"contradiction_rejected"}, {"contradiction_rejected"}),
    }
    output = []
    for experiment, mode in sorted({(r["experiment"], r["mode"]) for r in rows}):
        group = [r for r in rows if r["experiment"] == experiment and r["mode"] == mode]
        excluded = {r["id"] for r in group if r["observed"] in {"environment_error", "runtime_error"}}
        for side in ("before", "after"):
            for metric, (expected, observed) in measures.items():
                expected_rows = [r for r in group if r["side"] == side and r["expected"] in expected]
                eligible = [r for r in expected_rows if r["id"] not in excluded]
                numerator = sum(r["observed"] in observed for r in eligible)
                output.append(dict(experiment=experiment, mode=mode, side=side, metric=metric,
                                   numerator=numerator, denominator=len(eligible), excluded=len(expected_rows)-len(eligible),
                                   rate=numerator / len(eligible) if eligible else "NA"))
    return output


def run():
    fixtures = json.loads(FIXTURE.read_text(encoding="utf-8"))
    corpora = corpus_inputs(fixtures)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "OPENAI_", "PYTEST_", "COVERAGE_"))
           and k not in {"PYTHONPATH", "PYTHONHOME"}}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    python = sys.executable
    manifest = {
        "commits": fixtures["versions"], "python": sys.version, "platform": platform.platform(),
        "dependencies": json.loads(subprocess.check_output([python, "-m", "pip", "--disable-pip-version-check", "list", "--format=json"])),
        "fixture_sha256": digest(FIXTURE.read_bytes()), "runner_sha256": digest(Path(__file__).read_bytes()),
        "source_corpus_commit": fixtures["corpus_commit"], "settings": fixtures["settings"],
        "retrieval_modes": fixtures["retrieval_modes"], "live_llm": "not_run",
        "sample_hashes": {s["id"]: digest(canonical(s)) for s in fixtures["samples"]},
        "corpora": {name: dict(sha256=digest(canonical(docs)), files={f: digest(body.encode()) for f, body in docs.items()})
                    for name, docs in corpora.items()},
        "snapshots": [],
    }
    rows = []
    regression = []
    with tempfile.TemporaryDirectory(prefix="rag-before-after-") as temp:
        for experiment, versions in fixtures["versions"].items():
            for side, sha in versions.items():
                snapshot = Path(temp) / f"{experiment}-{side}"
                snapshot.mkdir()
                archive = git("archive", sha)
                with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
                    bundle.extractall(snapshot, filter="data")
                samples = [s for s in fixtures["samples"] if s["experiment"] == experiment]
                payload = {"samples": samples, "corpora": corpora, "settings": fixtures["settings"],
                           "retrieval_mode": fixtures["retrieval_modes"][experiment]}
                (snapshot / "replay-input.json").write_bytes(canonical(payload))
                replay = subprocess.run([python, "-B", str(Path(__file__).resolve()), "--worker", experiment, str(snapshot)],
                                        cwd=snapshot, env=env, capture_output=True, text=True)
                if replay.returncode:
                    raise RuntimeError(f"{experiment} {side} replay failed: {replay.stderr}")
                for row in json.loads((snapshot / "replay-output.json").read_text()):
                    rows.append({"side": side, "sha": sha, **row})
                result = subprocess.run([python, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "tests"],
                                        cwd=snapshot, env=env, capture_output=True, text=True)
                summary = (result.stdout.strip().splitlines() or ["empty pytest output"])[-1]
                meta = dict(experiment=experiment, side=side, sha=sha, archive_sha256=digest(archive),
                            pytest_exit=result.returncode, pytest_summary=summary)
                manifest["snapshots"].append(meta)
                regression.append(f"{experiment} {side} {sha}\npython -B -m pytest -p no:cacheprovider -q tests\n"
                                  f"Exit: {result.returncode}\n{result.stdout}\n{result.stderr}")
                print(f"{experiment} {side}: {summary}", flush=True)
    for row in rows:
        other = next(r for r in rows if r["id"] == row["id"] and r["mode"] == row["mode"] and r["side"] != row["side"])
        before, after = (row, other) if row["side"] == "before" else (other, row)
        if {before["status"], after["status"]} & {"environment_error", "runtime_error"}:
            change = "uncomparable"
        elif before["status"] == "assertion_failed" and after["status"] == "passed":
            change = "fixed"
        elif before["status"] == "passed" and after["status"] == "assertion_failed":
            change = "regression"
        else:
            change = "unchanged"
        row["pair_change"] = change
    metrics = calculate_metrics(rows)
    write_csv("samples.csv", [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in r.items()} for r in rows])
    write_csv("metrics.csv", metrics)
    (HERE / "regression.txt").write_text("\n\n".join(regression), encoding="utf-8")
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("ID mode side observed status pair_change")
    for row in rows:
        print(*(row[k] for k in ("id", "mode", "side", "observed", "status", "pair_change")))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        run()
