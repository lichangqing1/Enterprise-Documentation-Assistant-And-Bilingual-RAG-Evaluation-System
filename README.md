# Enterprise Documentation Assistant & Bilingual RAG Evaluation System

## Project overview

This project pairs a document Q&A application with a bilingual RAG evaluation harness. Users can index a separate enterprise document collection and inspect the evidence behind an answer. Engineers can replay known failures, compare behavior across Git revisions, and check aggregate quality gates.

## Product capabilities

| Capability | Implementation and validation |
|---|---|
| Enterprise document management | Upload and validate UTF-8 Markdown and text files, list the collection, and rebuild a session-local index. pytest covers input validation, corpus isolation, and stale indexes. |
| Extractive Q&A | Search with lexical, local semantic, or hybrid retrieval. Return supported prose or Markdown-table facts with citations, or refuse when evidence is insufficient. Covered by local pipeline and integration tests. |
| Optional LLM-grounded Q&A | Pass retrieved evidence through a deterministic gate and validate structured responses, citations, numbers, and permission claims. Automated coverage uses provider doubles. |
| Evaluation dashboard | Display saved suite totals and case-level outcomes. Missing or malformed artifacts are reported explicitly. Over-extraction is shown as unmeasured. |
| Compatibility API | FastAPI serves legacy customer-support Q&A and evaluation routes. API tests use an in-process client. The retained test-generation workflow has separate [legacy compatibility documentation](docs/AI_ASSISTED_TESTING.md). |

![Enterprise document management interface](docs/screenshots/enterprise-document-management.png)

*Upload, index status, and collection management.*

![Extractive enterprise question answering](docs/screenshots/enterprise-extractive-qa.png)

*An incident response target extracted from a Markdown table, with a citation and retrieved evidence.*

![LLM-grounded enterprise question answering](docs/screenshots/enterprise-llm-grounded_qa.png)

*Historical capture of a configured LLM-grounded session.*

## Quality evidence

| Evidence | Result | Verification scope |
|---|---|---|
| Repository pytest | **181 passed** | Re-run for this portfolio review in an isolated copy based on `ffc63a3`, with the existing local Python edits copied in. |
| Before/After replay | **6 samples, 24 observations, 12 paired comparisons** | Re-run for this review. Both output CSVs matched the saved originals byte for byte. Four pairs changed from failing to passing, with zero new regressions on these fixtures. |
| Main, Challenge, Legacy Security, Enterprise Safety | **73/73, 26/26, 12/12, 15/15** | Saved benchmark artifacts from a prior run. Main includes the 12 Legacy Security cases. |
| Regression quality gates | **9/9** | Prior verification against the saved main summary. |

The [Before/After evidence package](reports/before-after/README.md) links fixed inputs, full commit SHAs, metrics, and historical snapshot pytest logs. On the targeted cases, the warranty false-acceptance count fell from **1/1 to 0/1**. The permission false-refusal count fell from **1/2 to 0/2**, with the explicit contradiction blocked in both versions **(1/1)**. These denominators describe small, deterministic test cohorts.

The dashboard reports four saved suites independently. The enterprise safety suite has 15 cases. The prompt-injection category groups nine cases across legacy and enterprise artifacts. See [testing and reproduction](docs/TESTING.md) and [metric definitions](docs/EVALUATION_METRICS.md).

![Evaluation dashboard quality categories](docs/screenshots/evaluation-dashboard.png)

*Case-level quality categories with measured, derived, and unmeasured results.*

![Saved evaluation suite overview and enterprise safety cases](docs/screenshots/enterprise-safety.png)

*Saved suite totals and expanded enterprise safety outcomes.*

## Architecture

```text
Enterprise documents → validation and chunking → session-local retrieval index
                                                     ↓
Question → retrieve evidence → extractive answer or grounded LLM service
                                                     ↓
                                       answer, citations, evidence

Legacy corpus + benchmark cases → evaluator → saved results → dashboard and gates
```

[app.py](app.py) is the Streamlit entry point. Enterprise files live under `data/enterprise_documents/`. Legacy Q&A and its benchmarks use `data/documents/`. The retriever factory keeps backend selection separate from answering. The grounded LLM service checks evidence before a provider request and validates the returned payload against retrieved sources. See [architecture details](docs/ARCHITECTURE.md) and [security evaluation](docs/SECURITY_EVALUATION.md).

## Run locally

From the repository root, use Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Select **Enterprise documentation**, add a `.md` or `.txt` file if needed, and click **Validate and reindex collection** before asking a question. **Extractive** mode runs with the local backend and requires no API key.

To try **LLM grounded**, set `LLM_API_KEY` or `OPENAI_API_KEY` in the environment before launch. Optional settings are `LLM_MODEL`, `LLM_API_BASE`, and `LLM_TIMEOUT`. The configured provider receives retrieved enterprise evidence when an eligible question is submitted in this mode.

Optional vector dependencies and the legacy API service:

```bash
.venv/bin/python -m pip install -r requirements-vector.txt -c requirements.txt
.venv/bin/python -m uvicorn api:app --reload --port 8001
```

The API documentation is available at `http://127.0.0.1:8001/docs`.

## Reproduce the tests and experiments

```bash
.venv/bin/python -m pytest -q
```

See [the isolated Before/After replay instructions](reports/before-after/README.md) to reproduce the paired experiments while preserving the checked-in evidence. [Testing and Reproducibility](docs/TESTING.md) lists the four benchmark runners, the nine quality gates, and the legacy generated-asset test entry point. The benchmark runners write results under `results/`.

## Known limitations

- Extractive answers can include extra, unrelated content. The replay fixtures expose examples, and the dashboard has no dedicated over-extraction rate.
- The legacy emitted Python pytest template still imports `src.evaluator`, which no longer exists. Its standalone collection has reproduced an import error. The default generated-asset tests exercise the JSON fixtures through `tests/test_generated_assets.py`.
- Live-provider end-to-end evaluation and FAISS model loading, indexing, and retrieval were outside this review. Historical screenshots and Mock replay have their own evidence scopes.
- The grounding checks and benchmark metrics use deterministic rules and proxies. A source filename alone does not establish claim support. The fixed suites measure the behaviors encoded in their cases.
- Uploaded documents are limited to UTF-8 Markdown and text. The enterprise index must be rebuilt in a new session. Production authentication, tenant isolation, and multi-user access controls are outside the implementation.

[Quality case studies](docs/QUALITY_CASE_STUDIES.md) document the motivating defects and their regression tests.
