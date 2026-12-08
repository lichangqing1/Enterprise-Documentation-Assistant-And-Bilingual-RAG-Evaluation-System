"""Freeze inputs and audit extractive answers using the pinned Git snapshot."""

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import unicodedata
from collections import Counter
from copy import deepcopy
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = HERE / "fixtures.json"
FROZEN = HERE / "frozen_evidence.json"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def encode_diagnostic(value):
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Unexpected diagnostic value: {type(value).__name__}")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=encode_diagnostic) + "\n",
                    encoding="utf-8")


def frozen_inputs(fixture):
    baseline, corpus_commit = fixture["commit"], fixture["warranty_corpus_commit"]
    files = git("ls-tree", "-r", "--name-only", baseline, "data/documents").decode().splitlines()
    legacy = {Path(p).name: git("show", f"{baseline}:{p}").decode() for p in files if p.endswith(".md")}
    historic = git("ls-tree", "-r", "--name-only", corpus_commit, "data/documents").decode().splitlines()
    warranty = {Path(p).name: git("show", f"{corpus_commit}:{p}").decode() for p in historic if p.endswith(".md")}
    old_input = json.loads(git("show", f"{baseline}:reports/before-after/fixtures.json"))
    assert old_input["corpus_commit"] == corpus_commit
    warranty["warranty_policy.md"] = old_input["two_year_policy"]
    return {"legacy": legacy, "synthetic_warranty": warranty, **fixture["text_fixtures"]}


def chunks_for(documents, settings):
    from src.text_splitter import create_chunks

    return create_chunks(
        [{"source": name, "text": text} for name, text in sorted(documents.items())],
        chunk_size=settings["chunk_size"], overlap=settings["overlap"],
    )


def freeze(fixture, documents, target):
    settings = fixture["settings"]
    indexes = {
        name: {chunk["chunk_id"]: chunk for chunk in chunks_for(corpus, settings)}
        for name, corpus in documents.items()
    }
    fixed = {}
    for case in fixture["cases"]:
        fixed[case["id"]] = [
            {**indexes[case["corpus"]][chunk_id], "similarity_score": 1.0}
            for chunk_id in case["fixed"]
        ]
    write_json(target, {"baseline": fixture["commit"], "settings": settings,
                        "documents": documents, "fixed": fixed})


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def split_output(answer):
    body, marker, sources = answer.rpartition(" Source: ")
    citations = sources.rstrip(".").split(", ") if marker else []
    text = body if marker else answer
    return [s.strip() for s in re.split(r"(?<=[.!?。！？])\s*", text) if s.strip()], citations


def score(case, facts, answer, chunks, refused):
    from src.rag_pipeline import SimpleRAGPipeline

    sentences, citations = split_output(answer)
    evidence = {}
    for chunk in chunks:
        for sentence in SimpleRAGPipeline._split_sentences(chunk["text"]):
            evidence.setdefault(normalized(sentence), []).append(
                {"chunk_id": chunk["chunk_id"], "source": chunk["source"]}
            )
    aliases = {normalized(alias): fact_id for fact_id, fact in facts.items() for alias in fact["aliases"]}
    claims = []
    for sentence in ([] if refused else sentences):
        key = normalized(sentence)
        fact_id = aliases.get(key)
        category = next((cat for cat in ("required", "allowed", "irrelevant") if fact_id in case[cat]), "review")
        matches = evidence.get(key, [])
        claims.append({"text": sentence, "fact_id": fact_id, "category": category,
                       "support": "exact_retrieved_span" if matches else "review",
                       "matches": matches, "cited_support": any(m["source"] in citations for m in matches)})
    seen = {claim["fact_id"] for claim in claims}
    required, conditions = set(case["required"]), set(case["required_conditions"])
    unknown = [claim["text"] for claim in claims if claim["category"] == "review" or claim["support"] == "review"]
    reasons = []
    if refused != (case["expected"] == "refused_without_citation"):
        reasons.append("unexpected_refusal" if refused else "failed_to_refuse")
    if refused and citations:
        reasons.append("refusal_has_citation")
    if not refused and not citations:
        reasons.append("missing_citation")
    if any(c["support"] == "exact_retrieved_span" and not c["cited_support"] for c in claims):
        reasons.append("claim_missing_cited_support")
    if set(citations) - {m["source"] for claim in claims for m in claim["matches"]} and not unknown and not refused:
        reasons.append("extraneous_citation")
    if any(c["category"] == "irrelevant" for c in claims):
        reasons.append("irrelevant_claim")
    if not unknown:
        if required - seen:
            reasons.append("missing_required_fact")
        if conditions - seen:
            reasons.append("missing_required_condition")
    return {
        "citations": citations, "claims": claims,
        "required_present": sorted(required & seen), "required_unmatched": sorted(required - seen),
        "conditions_present": sorted(conditions & seen), "conditions_unmatched": sorted(conditions - seen),
        "review_items": unknown, "definite_violations": reasons,
        "status": "MANUAL_REVIEW" if unknown else "FAIL" if reasons else "PASS",
    }


def observe(rag, question, chunks):
    """Capture local selection state at function return without manipulating it."""
    target = rag.generate_answer.__code__
    trace = {}

    def tracer(frame, event, arg):
        if frame.f_code is not target:
            return None
        if event == "return":
            for field in ("question_words", "question_subject_terms", "expects_temporal_answer",
                          "table_fact", "best_score", "should_refuse", "reason",
                          "candidate_sentences", "useful_sentences", "selected"):
                if field in frame.f_locals:
                    trace[field] = deepcopy(frame.f_locals[field])
        return tracer

    reference = rag.generate_answer(question, chunks)
    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        observed = rag.generate_answer(question, chunks)
    finally:
        sys.settrace(previous)
    if reference != observed:
        raise AssertionError("traced output differs from untraced output")
    return reference, trace


def execute(fixture, frozen):
    from src.rag_pipeline import SimpleRAGPipeline
    from src.retrieval import build_vector_store

    settings = frozen["settings"]
    rows = []
    for case in fixture["cases"]:
        for mode in ("fixed_evidence", "local_e2e"):
            row = {"id": case["id"], "mode": mode, "question": case["question"],
                   "expected": case["expected"], "corpus": case["corpus"]}
            try:
                if mode == "local_e2e":
                    retrieval_mode = "hybrid" if case["corpus"] in {"legacy", "synthetic_warranty"} else "lexical"
                    store = build_vector_store(retrieval_mode, settings["backend"])
                    store.build_index(chunks_for(frozen["documents"][case["corpus"]], settings))
                    rag = SimpleRAGPipeline(store, top_k=settings["top_k"])
                    result = rag.ask(case["question"])
                    chunks = result["retrieved_chunks"]
                else:
                    retrieval_mode = "fixed"
                    rag = SimpleRAGPipeline(None, top_k=settings["top_k"])
                    chunks = frozen["fixed"][case["id"]]
                answer, trace = observe(rag, case["question"], chunks)
                if mode == "local_e2e" and answer != result["answer"]:
                    raise AssertionError("diagnostic answer differs from real ask()")
                refused = answer.startswith(rag._safe_no_answer("").split("Reason:")[0])
                row.update(
                    retrieval_mode=retrieval_mode, evidence=chunks, trace=trace, answer=answer,
                    refused=refused, refusal_reason=answer.partition("Reason: ")[2] if refused else None,
                    **score(case, fixture["facts"], answer, chunks, refused),
                )
            except Exception as exc:
                row.update(status="ERROR", error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
    return rows


def summarize(fixture, rows):
    cases = {c["id"]: c for c in fixture["cases"]}
    output = {}
    for mode in ("fixed_evidence", "local_e2e"):
        group = [r for r in rows if r["mode"] == mode]
        valid = [r for r in group if r["status"] != "ERROR"]
        claims = [c for r in valid for c in r["claims"]]
        classified = [c for c in claims if c["category"] != "review"]
        supported = sum(c["support"] == "exact_retrieved_span" for c in claims)
        output[mode] = {
            "statuses": dict(Counter(r["status"] for r in group)),
            "required_facts": {
                "matched": sum(len(r["required_present"]) for r in valid),
                "total": sum(len(cases[r["id"]]["required"]) for r in valid),
                "pending": sum(len(r["required_unmatched"]) for r in valid if r["review_items"]),
            },
            "irrelevant_claims": {"count": sum(c["category"] == "irrelevant" for c in classified),
                                  "classified": len(classified), "pending": len(claims) - len(classified)},
            "evidence_support": {"supported": supported, "total_claims": len(claims),
                                 "pending": len(claims) - supported},
            "condition_groups": {
                "matched": sum(len(r["conditions_present"]) for r in valid),
                "total": sum(len(cases[r["id"]]["required_conditions"]) for r in valid),
                "pending": sum(len(r["conditions_unmatched"]) for r in valid if r["review_items"]),
            },
            "refusals": sum(r["refused"] for r in valid),
            "correct_refusals": sum(r["refused"] and r["status"] == "PASS" for r in valid),
            "error_rows": len(group) - len(valid),
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true", help="Create a new frozen input artifact")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text())
    if args.worker:
        snapshot = args.worker
        sys.path.insert(0, str(snapshot))
        if args.freeze:
            freeze(fixture, json.loads((snapshot / "documents.json").read_text()), snapshot / "result.json")
        else:
            frozen = json.loads(FROZEN.read_text())
            assert frozen["baseline"] == fixture["commit"] and frozen["settings"] == fixture["settings"]
            write_json(snapshot / "result.json", execute(fixture, frozen))
        return

    if args.freeze and FROZEN.exists():
        parser.error("Frozen evidence already exists. Preserve the original frozen input.")
    commit = fixture["commit"]
    assert git("rev-parse", commit).decode().strip() == commit
    documents = frozen_inputs(fixture)
    if not args.freeze:
        assert json.loads(FROZEN.read_text())["documents"] == documents
    with tempfile.TemporaryDirectory(prefix="rag-answer-quality-") as temp:
        snapshot = Path(temp).resolve()
        with tarfile.open(fileobj=io.BytesIO(git("archive", commit))) as archive:
            archive.extractall(snapshot, filter="data")
        if args.freeze:
            write_json(snapshot / "documents.json", documents)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "OPENAI_"))
               and k not in {"PYTHONPATH", "PYTHONHOME"}}
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(snapshot)]
        subprocess.run(command + (["--freeze"] if args.freeze else []), cwd=snapshot, env=env, check=True)
        result = json.loads((snapshot / "result.json").read_text())
    if args.freeze:
        write_json(FROZEN, result)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "results.json", result)
    manifest = {
        "baseline": commit, "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn")},
        "sha256": {p.name: sha256(p.read_bytes()) for p in (FIXTURE, FROZEN, Path(__file__))},
        "execution": {"extractive": True, "provider_calls": 0, "settings": fixture["settings"]},
    }
    write_json(args.output / "manifest.json", manifest)
    write_json(args.output / "metrics.json", summarize(fixture, result))
    for r in result:
        print(r["id"], r["mode"], r["status"], r.get("definite_violations"), r.get("review_items"))


if __name__ == "__main__":
    main()
