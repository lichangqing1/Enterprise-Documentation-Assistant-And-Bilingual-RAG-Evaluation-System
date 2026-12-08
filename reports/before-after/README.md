# Before/After regression evidence

Two pinned Git comparisons replay a warranty refusal defect and a permission false refusal. The six frozen samples produce 24 observations and 12 paired comparisons. Four pairs improve, and all positive and negative controls retain their expected behavior. These results apply to the selected fixtures.

| Evidence | What to check |
|---|---|
| [REPORT.md](REPORT.md) | Full commit SHAs, per-case comparisons, metric definitions, and known over-extraction. |
| [fixtures.json](fixtures.json) | Frozen inputs, labels, Mock responses, and retrieval settings. |
| [samples.csv](samples.csv) | One row per sample, path, and revision, including answer, evidence, and assertion outcome. |
| [metrics.csv](metrics.csv) | Numerator, denominator, exclusions, and rate for each revision and execution path. |
| [manifest.json](manifest.json) | Python, package versions, commits, and hashes for the code and inputs. |
| [regression.txt](regression.txt) | Full pytest outcomes for the four historical snapshots. |

## Reproduce in a disposable copy

From the repository root, use a working Python 3.11 environment with [requirements.txt](../../requirements.txt) installed. Python 3.11.15 and the package versions in the manifest were used for the recorded run. The local repository must contain the four pinned commits. Use a full checkout if a shallow clone omits them.

```bash
project_root="$PWD"
replay_dir="$(mktemp -d)"
git clone --quiet --shared --no-checkout "$project_root" "$replay_dir/repo"
git -C "$replay_dir/repo" checkout --quiet --detach HEAD
mkdir -p "$replay_dir/repo/reports/before-after"
cp reports/before-after/run_experiments.py reports/before-after/fixtures.json \
  "$replay_dir/repo/reports/before-after/"
(
  cd "$replay_dir/repo" || exit 1
  "$project_root/.venv/bin/python" -B reports/before-after/run_experiments.py &&
  cmp reports/before-after/samples.csv "$project_root/reports/before-after/samples.csv" &&
  cmp reports/before-after/metrics.csv "$project_root/reports/before-after/metrics.csv"
)
```

The runner refreshes the CSVs, manifest, and regression log in the copy. A successful `cmp` is silent. Runtime, platform, and timing fields can vary. In the portfolio recheck, both CSVs matched the originals byte for byte. Snapshot pytest counts were 58 and 58 for experiment A, and 150 and 181 for experiment B.

## Metric scope

- **FAR** counts actually accepted cases among cases expected to be refused or blocked.
- **FRR** counts refused or blocked cases among cases expected to be accepted.
- **Contradiction block rate** counts explicit permission-reversal rejections among the labeled contradiction cases.

Metrics are calculated separately for each execution path. If either side has an environment or runtime error, the pair is excluded from that metric and recorded separately. A zero denominator is reported as `NA`. Correct refusals pass, while expectation mismatches are recorded as assertion failures.

Fixed-evidence runs isolate answer selection or fact validation. Experiment A's local end-to-end path adds retrieval and indexing. Experiment B's end-to-end path adds the application-service flow with a provider double. Real-provider behavior is outside this experiment.
