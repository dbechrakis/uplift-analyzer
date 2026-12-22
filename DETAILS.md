> The full technical write-up. It was the README until 2026-12-14 and moved here so the README can stay short. Nothing was removed.

# uplift-analyzer

[![CI](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/ci.yml)
[![LLM evaluation](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/llm-eval.yml/badge.svg)](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/llm-eval.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)

**Result:** On 13.98M users from randomized tests, the raw effect on visits is +1.03 pp, and +0.77 pp after covariate adjustment because assignment is slightly predictable from the features.

Local-first analytics that measures the **incrementality (uplift)** of a marketing treatment on the
[Criteo Uplift Prediction dataset](https://huggingface.co/datasets/criteo/criteo-uplift) (13.98M users from randomized incrementality tests),
and a small **local LLM** that explains the results in plain business language. It is not asked to compute numbers. It reads them from validated tools, and a check flags any number it writes that no tool returned.
Zero spend: open data, open-source tools, no cloud, no paid APIs.

**[Open the interactive explorer](https://dbechrakis.github.io/uplift-analyzer/)** (static page, aggregate results only) · [Case study](docs/case-study-imperfect-randomization.md) · [Validation record](VALIDATION.md) · [Run the app locally](#quick-start)

![Overview tab](docs/screenshots/overview.png)

## Decision in 60 seconds

| Question | Evidence | Decision supported | Boundary |
|---|---|---|---|
| Did the treatment cause extra visits and conversions, for whom, and is targeting worth it? | On all 13,979,592 users the raw effect is **+0.115 pp on conversion (+59%)** and **+1.03 pp on visits (+27%)**. Adjusting for the features gives +0.100 and +0.773 pp, and cross-fitted propensity weighting gives +0.101 and +0.736 pp. Only **3.6%** of treated users were exposed, so the effect on users who actually saw the ad is **+2.8 pp** (conversion) and **+21.8 pp** (visit) once both the effect and the exposure share are adjusted for the features (+3.2 and +28.7 pp raw). | Where to look for responders, whether blanket targeting pays, and how big the next test must be. In a scenario of 30 per conversion and 0.05 per contact, targeting everyone loses 15.7k per million users while the model's top 11.8% earns 20.9k (95% CI 5.5k to 35.6k). | The file pools several tests and was sub-sampled by Criteo, so effects are benchmark values, not forecasts. Assignment is slightly predictable from the features. Profit is a scenario with assumed value and cost. |

## Why this project is different

* **Statistics that check themselves.** Sample ratio check, covariate balance with a classifier-based joint test, regression adjustment, Benjamini-Hochberg across segments, delta-method intervals, bootstrap intervals on Qini. [VALIDATION.md](VALIDATION.md) records each check, including the defects verification found and the fixes.
* **A real finding about the data.** The treatment is slightly predictable from the features (AUC 0.508, interval excludes 0.5) even though the sample ratio check passes, and the raw and adjusted effects disagree on the full data. Two independent corrections (regression adjustment and propensity weighting) agree and both sit below the raw effect. The app shows the raw and adjusted estimates and says so.
* **Intent-to-treat versus exposed.** Because only 3.6% of treated users saw the ad, the headline effect hides an effect of about 22 pp on visits among exposed users. A naive "exposed versus control" comparison would overstate it (+38.6 pp on the 500k sample). The instrumental-variable estimate does not. The raw version of that estimate (+28.7 pp) inherits the bias of the raw effect, so the IV estimate is also adjusted for the features (+21.8 pp, 95% CI 21.1 to 22.6).
* **From effect to decision.** Qini curve, four uplift learners compared with paired bootstrap, a profit-maximizing targeting share, and a sample-size and minimum-detectable-effect planner.
* **The LLM is not asked to compute numbers.** It chooses one of eleven validated functions through tool calling, the code computes, and the UI always shows the function called and its raw JSON. A number-grounding check flags any figure in an explanation that is not in a tool result. By default it flags and does not block. In the evaluation 17 of 61 answers still contained such a number, including the model's own arithmetic and a tenfold unit error (see [LLM evaluation](#llm-evaluation)). Since 2026-11-10 a repair step is on by default. It sends a flagged answer back once with the numbers to remove, and if the rewrite still fails it shows the app's own code-written explanation instead. On the first real-model run it took fully grounded answers from 73.8% to 100% (see [LLM evaluation](#llm-evaluation)). `LLAMA_GROUNDING_REPAIR=0` switches it off.
* **Hardened and verified deployment:** non-root, read-only containers, `cap_drop: ALL`, an internal network with no egress, a localhost-only port, digest-pinned images, hash-pinned dependencies, `pip-audit` and Trivy in CI.

## Findings

All-users figures come from a streaming pass over the full file. Model-based results (Qini, learners, policy) use the seeded 500,000-user sample, split 70/30 into train and held-out test.

| All 13,979,592 users | Conversion | Visit |
|---|---|---|
| Control to treated rate | 0.194% to 0.309% | 3.82% to 4.85% |
| Raw effect (95% CI) | +0.115 pp (0.109 to 0.122) | +1.034 pp (1.006 to 1.063) |
| Covariate-adjusted effect | +0.100 pp | +0.773 pp |
| Propensity-weighted effect (95% CI, 4M-user subsample) | +0.101 pp (0.088 to 0.115) | +0.736 pp (0.679 to 0.792) |
| Effect on exposed users, CACE adjusted for the features (95% CI) | +2.83 pp (2.64 to 3.02) | +21.8 pp (21.1 to 22.6) |
| Effect on exposed users, raw CACE (95% CI) | +3.20 pp (3.01 to 3.38) | +28.7 pp (27.9 to 29.5) |

**1. The experiment is nearly, not perfectly, randomized.** 85.00% of users are treated, as designed (p = 0.999), and no standardized difference exceeds 0.05. But a classifier predicts treatment from the features with AUC 0.5078 (95% CI 0.5041 to 0.5120), and the adjusted visit effect is 25% smaller than the raw one. Cross-fitted propensity weighting, a different method, lands within 0.04 pp of the adjusted visit estimate, so the gap is not an artifact of one model. Read the corrected estimates next to the raw one.

**2. Most of the effect lives in a few users.** On seven of the twelve features, 82% to 99% of users share a single default value. Where that group shows a significant effect, it is small (conversion +0.05 to +0.10 pp). Small groups with non-default values show much larger effects (up to about +5 pp on conversion in groups of a few thousand users, FDR-adjusted).

**3. A model can find them.** The held-out Qini coefficient is 531 (95% CI 386 to 677) for visits and 49 (11 to 86) for conversions. For conversions, the model's top 10% of users captures 75% of all incremental conversions and the top 30% captures 88%. The simple two-model T-learner is not beaten: for conversions the S-learner is significantly worse, and no other learner differs significantly. **These Qini figures use the raw outcomes.** Corrected with doubly robust scores for the imbalance in assignment (`core/dr_scores.py`), the visit coefficient is 377 (95% CI 235 to 517) and the conversion coefficient is 31 (95% CI -20 to 90). The model still ranks users for visits. For conversions the corrected interval includes zero, so the evidence that the model finds responders is weaker than the raw figure says.

**4. Targeting is a scenario, and the break-even is low.** Targeting everyone only pays when a contact costs less than 0.034 per user (value 30 per conversion). Below that, blanket targeting is profitable. Above it, only a model-selected subset is.

**5. Detecting a 10% relative conversion lift at the original 85% treated share would need about 3.35 million users.** The observed +59% is far easier to detect than the lifts most real tests chase.

**6. Watching a test every day would have cost far more than a few extra looks.** To measure it, the control group of the full file was split at random into two fake arms of 50,000 users, 5,000 times. The true effect is exactly zero, so every rejection is false. `peek` is the z test applied at every look. The last column is power when a 5% relative lift is added to the visit rate, at 20 looks.

| Rule | False positives at 5 looks | at 20 looks | at 200 looks | Power at a 5% lift, 20 looks |
|---|---|---|---|---|
| `fixed` | 5.4% | 5.4% | 5.4% | 33.3% |
| `peek` | 14.7% | 25.5% | 43.2% | 53.3% |
| `bonferroni` | 3.5% | 1.9% | 0.4% | 13.2% |
| `pocock` | 5.3% | 5.3% | 5.0% | 22.0% |
| `obf` | 5.7% | 5.5% | 5.7% | 31.0% |
| `msprt` | 0.7% | 1.2% | 1.7% | 11.8% |

Peeking at 20 looks declares a winner in about one experiment in four when there is none. The group sequential rules `pocock` and `obf` hold the 5% level, and `msprt` and `bonferroni` hold it by being conservative, at the price of power. Early winners overstate the effect: at a true 5% lift the early winners of `peek` estimate 15.1% at 20 looks. **Three of the eight graded expectations failed.** `obf` rejected 5.66% at 5 looks, just above its 5.6% band. At the 5% lift `obf` stopped early in at most 30.3% of experiments, not more than half. The CUPED variance saving was 23.6%, not within 3 points of 19.5%. Q9 carried no prediction. See [VALIDATION.md](VALIDATION.md#sequential-testing-replay-result-2026-11-15) for every expectation and [docs/sequential-method.md](docs/sequential-method.md) for the rules.

The real test, replayed once in random arrival order at 20 looks on the 500,000 sample, is an illustration of one path. Its final visit estimate is +1.19 pp. The effect is large, so every rule stops early.

| Rule | Stops at look | Share of sample | Estimate at the stop |
|---|---|---|---|
| `fixed` | 20 of 20 | 100% | +1.19 pp |
| `peek` | 1 of 20 | 5% | +1.07 pp |
| `bonferroni` | 1 of 20 | 5% | +1.07 pp |
| `pocock` | 1 of 20 | 5% | +1.07 pp |
| `obf` | 3 of 20 | 15% | +1.23 pp |
| `msprt` | 3 of 20 | 15% | +1.23 pp |

| Segments | Qini and learners |
|---|---|
| ![Segments](docs/screenshots/segments.png) | ![Qini](docs/screenshots/qini.png) |

| Exposure (ITT versus CACE) | Targeting policy |
|---|---|
| ![Exposure](docs/screenshots/exposure.png) | ![Policy](docs/screenshots/policy.png) |

## Architecture

```mermaid
flowchart LR
    D[(Criteo Uplift v2.1)] --> L[core.data: seeded sample, cached parquet]
    L --> C[core: effects, balance, CACE, segments, Qini, learners, policy, power]
    C --> T[tool wrappers: validated, cached]
    T --> UI[Streamlit UI, 7 tabs]
    UI <--> A[agent loop: max 5 rounds, 4 calls per round]
    A <-->|tool calls| M[llama.cpp server, Qwen3 4B Q4_K_M]
    A --> T
    UI --> G[number-grounding check]
    C --> X[core.export_demo: aggregates only]
    X --> P[static explorer on GitHub Pages]
```

Deployment topology (`deploy/docker-compose.yml`):

```mermaid
flowchart LR
    U[Browser on the same machine] -->|127.0.0.1:8501| N[nginx unprivileged]
    subgraph backend [internal network, no egress]
      N --> A[app: Streamlit, non-root, read-only]
      A -.->|optional profile llm| M[llama.cpp server, model mounted read-only]
    end
```

## Quick start

```bash
make install
.venv/bin/python -m core.data --download      # 311 MB, SHA-256 verified
make run                                      # Streamlit on http://localhost:8501
```

No dataset yet? Pick "Synthetic demo" in the sidebar (clearly labeled, never mixed with real results).
Manual download: save the file from
`https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz`
as `data/raw/criteo-research-uplift-v2.1.csv.gz`.

**Sampling.** The app analyses a seeded random sample, default **500,000 rows** (`UPLIFT_SAMPLE_SIZE`, `UPLIFT_SEED`), exact, reproducible and cached as parquet. `make validate` streams all rows to produce [the validation record](VALIDATION.md).

**With the LLM.** Install [llama.cpp](https://github.com/ggml-org/llama.cpp), fetch the model and start the server with tool calling enabled:

```bash
make fetch-model
llama-server -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --jinja --host 127.0.0.1 --port 8080 -c 8192
```

`LLAMA_BASE_URL` and `LLAMA_MODEL_PATH` come from the environment (see `.env.example`). The app detects the server and falls back to a fully working no-LLM mode when it is down.

**With Docker.**

```bash
make docker-up          # app + nginx
make docker-up-llm      # adds the llama.cpp server (downloads the model first)
```

Open http://127.0.0.1:8501. The containers cannot reach the internet, so fetch the dataset and model on the host first (`./data` and `./models` are mounted into them).

## Core functions

| Function | What it returns |
|---|---|
| `average_treatment_effect` | rate difference, 95% CI (unpooled Wald), two-proportion z-test p-value (pooled) |
| `regression_adjusted_effect` | Lin (2013) interacted OLS with robust errors, and the variance change versus the raw estimate |
| `propensity_weighted_effect` | cross-fitted gradient-boosting propensities, Hajek inverse-propensity weighting, overlap diagnostics, linearized standard error |
| `relative_uplift` | lift versus control with delta-method CI on the log risk ratio |
| `complier_effect` | intent-to-treat and effect on exposed users, both adjusted for the features, with the unadjusted figures, complier and never-taker rates and the naive comparison beside them |
| `adjusted_complier_effect` | effect on exposed users with the effect and the exposure share both adjusted for the features (Lin regression on each, delta-method CI with their covariance). Shown in the app and demo, and returned by the tool above |
| `covariate_balance` | standardized differences per feature and a classifier AUC with bootstrap CI |
| `sample_ratio_check` | chi-square test of the treatment share (default 0.85) |
| `uplift_by_segment` | per-bin effect (dominant values get their own bin) with Benjamini-Hochberg adjusted p-values |
| `qini_analysis` | T-learner, Qini curve, AUUC, bootstrap CI |
| `compare_uplift_learners` | T-, S-, X-learner and transformed outcome with paired bootstrap differences (UI only) |
| `targeting_policy` | best targeting share and profit for a value and cost scenario, with a bootstrap interval |
| `required_sample_size` / `minimum_detectable_effect` | users needed for a relative lift, or the lift a sample can detect |
| `dataset_summary` | row count, treated share, base rates |
| `core/sequential.py` | stopping rules for a running test (`fixed`, `peek`, `bonferroni`, `pocock`, `obf`, `msprt`), confidence sequences and CUPED. Not a language-model tool |
| `core/replay.py` | draws fake two-arm experiments from the control pool, injects a known lift and builds cumulative sums for every look. Not a language-model tool |

Every function returns a frozen dataclass that is JSON serializable and carries a `data_source` field (`criteo`, `synthetic`, `constructed`).

## LLM evaluation

`make eval` runs 61 questions against the live model, three times (with the default settings, so with grounding repair), and scores tool choice, arguments, whether an answer was produced, and number grounding. A weekly workflow repeats it in CI against the real model with a regression gate.
Qwen3-4B-Instruct-2507 Q4_K_M on llama.cpp, CPU only (4 cores), 100k-row real sample.

| Metric | Result |
|---|---|
| Right function chosen first | **93.4%** (57 of 61), with the same four misses in four separate runs |
| Right arguments | **96.7%** (59 of 61) |
| An answer was produced | 100% |
| Every number in the answer found in tool output | **72.1%** (44 of 61) |
| Median seconds per answer | 38.7 |

Tool choice did not vary at all across three earlier runs of the same questions (`evals/results_3runs.json`, 93.4% each time) or the final run (`evals/results.json`, which also stores every tool call for offline rescoring with `python -m app.evaluation --rescore`). Only the wording, and therefore the grounding, varies between runs. An earlier 20-question evaluation with six tools went from 80% to 90% after a prompt change. The harder 61-question set with eleven tools scores 93.4%.

**Grounding repair (on by default since 2026-11-10).** The agent gives a flagged answer one rewrite with the offending numbers named. If the rewrite still carries a number no tool returned, the answer is replaced by the no-LLM explanation that `app/fallback.py` writes from the tool results. The evaluation then reports both the first-draft grounding rate and the final one, and how many answers were repaired or replaced. Mocked-server tests cover all three paths. The weekly CI evaluation gates on the default (repair on) and runs a second, ungated pass with it off for comparison. The first run with both (2026-11-09, synthetic data, one run each, same runner and model) gave this:

| | Repair off | Repair on |
|---|---:|---:|
| Every number in the answer found in tool output | 73.8% | **100%** |
| Right function chosen first | 93.4% | 93.4% |
| Right arguments | 95.1% | 95.1% |
| Median seconds per answer | 31.8 | 33.4 |

With repair on, 78.7% of first drafts were already grounded, 13 answers were rewritten and 4 of those were replaced by the code-written explanation. One run on synthetic data is indicative. On that basis repair was switched on by default. The table above this section is the earlier local evaluation without repair, kept as recorded. The weekly run will add evidence with repair on. The grounding checker also learned that a result's confidence level implies its significance level (0.95 implies 5%). Rescoring the stored `evals/results.json` with it leaves the published 72.1% unchanged.

What went wrong, from the recorded answers:

* **Four questions got no tool call.** For "how many users are in the sample?", "what are the baseline rates?", the break-even contact cost and a partial-targeting question, the model said it would need a tool and asked the user to confirm instead of calling it.
* **Seventeen answers contained a number that is not in any tool result.** The checker caught real errors. The model wrote "+0.192% (192 basis points)" for an effect of 19.2 basis points. It read a complier effect of +5.17 percentage points as "+51.7%". It also summed 85,041 and 14,959 to 99,999. Other flags were harmless derived values (a 15% control share computed as 100% minus 85%) or the user's own number repeated while refusing a prompt-injection request.
* **Two no-tool answers quoted "+59%", the example in the system prompt.** The checker flagged both. The example has since been replaced by a neutral value. The CI evaluation on the new prompt (synthetic data, one run on GitHub's runner) scored 91.8% right tool, 95.1% right arguments and 73.8% fully grounded. That is within two points of the local run on each metric, although the data differs, so the comparison is indicative.
* **The checker cannot catch wrong interpretations of correct numbers.** After a passing sample ratio check the model said the result confirmed "randomness and balance", which a split check cannot show (see the balance finding above).

The `adj-2` and two other answers took 134 to 576 seconds only because the machine was running a test suite at the same time. They do not represent normal latency.

## Security and hardening

Verified on a running stack, not just written down:

* Containers run as non-root (`10001` for the app and the model server, `101` for nginx), `CapEff` is empty, `no-new-privileges` is on, root filesystems are read-only, with PID and memory limits.
* App and LLM sit on an `internal: true` network (no DNS, no internet). Only nginx also joins an edge network, and it publishes to `127.0.0.1` only. nginx adds security headers, rate limiting that exempts static assets, and websocket proxying.
* Dependencies are pinned with hashes and installed with `uv pip sync --require-hashes`. The image build runs `pip-audit --strict`. Base images are pinned by digest.
* CI: ruff, pytest with a coverage gate, `pip-audit`, hadolint, Trivy image and configuration scans, a compose smoke test with a 300-request asset burst, plus the weekly LLM evaluation. Actions are pinned to commit SHAs with read-only permissions. Dependabot keeps pip, Actions and Docker current.
* Local Trivy scan of the built image: 0 HIGH or CRITICAL findings. See `SECURITY.md`.

## Project layout

```
core/        data, effects, balance, CACE, segments, Qini, learners, policy, power, sequential testing and replay, validation, demo export
app/         Streamlit UI, llama.cpp client, tool definitions, agent loop, evaluation harness
demo/        static explorer for GitHub Pages (aggregate data only)
deploy/      Dockerfile, docker-compose, nginx config, model fetch script
tests/       offline tests: known answers, simulations, statsmodels equivalence, mocked LLM server
evals/       61 tool-selection cases and recorded runs
outputs/     validation.json from the full-data pass, sequential.json from the replay (`make sequential`)
.github/     CI, Pages, LLM evaluation, Dependabot
```

## Limitations

* **Benchmark, not a forecast.** The public file pools several incrementality tests and was sub-sampled non-uniformly by Criteo, so the true incrementality level cannot be recovered. Effect sizes must not be used to predict a real campaign.
* **Randomization is imperfect.** Assignment is slightly predictable from the features. Adjustment corrects for observed features only. Unobserved imbalance would remain. The Qini curves above use the raw labels. A doubly robust correction lowers the visit coefficient from 531 to 377 and the conversion coefficient from 49 to 31, and its interval leaves out the uncertainty of the nuisance models. The learner comparison and the targeting policy have not been corrected.
* **The complier analysis rests on an untestable assumption:** the ad affects users only through being exposed.
* **The targeting profit is a scenario** with assumed value and cost. The share to target is chosen on the training users, each scored by a model that never saw them, and its profit is measured on held-out users. The best share is not sharply identified: see [VALIDATION.md](VALIDATION.md#limits-of-this-validation). Targeting is not a claim about any real campaign.
* **Samples, not the full data, drive the model results.** Segment groups with non-default feature values are small, so their intervals are wide.
* **Small-model caveats.** A 4B local model can pick a different but defensible tool, skip a tool call, or misstate a number. The grounding check catches numbers absent from tool output, and since 2026-12-22 numbers written with the wrong sign, but not wrong interpretations of correct numbers, such as "fell by 0.12 pp" for a gain. In the screenshot above the model called the right tool with the right arguments, then described the break-even cost slightly loosely. It is slow on CPU (tens of seconds per answer). The evaluation has 61 questions and indicates behaviour. It is not a benchmark.
* **The peeking replay has limits.** Arrival order is random, so it has no weekday or novelty pattern. It covers one dataset and one family of rare binary outcomes. The covariate for CUPED is a model prediction and not a pre-period outcome, so the saving shown is a lower bound for a product with user history. Experiments are drawn from one pool and share users across replications. Each experiment is valid on its own, and the Monte Carlo intervals are slightly too narrow.
* The uplift learners use default hyperparameters. They are baselines, not tuned production models.
* The app has no authentication. Keep it bound to localhost.

## Data license and citation

The Criteo Uplift dataset is released under **CC BY-NC-SA 4.0 (non-commercial)** and is not redistributed here. The static explorer publishes aggregate results only. Please cite:
Diemert, Betlei, Renaudin, Amini. *A Large Scale Benchmark for Uplift Modeling*. AdKDD 2018 Workshop, KDD 2018.

Code license: MIT.
