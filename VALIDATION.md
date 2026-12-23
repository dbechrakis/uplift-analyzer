# Validation record

**Scope of the latest review.** Rerun in the review of 2026-11-14: the corrected Qini evaluation on the default sample (`outputs/dr_qini.json`), the unit tests and lint. Recorded history and not rerun in that review: the full-file validation pass in `outputs/validation.json`, and the language-model evaluation, which the weekly workflow repeats. Command: `make check`, then `PYTHONPATH=. python -m core.dr_scores`.

Everything below was executed, not assumed. Numbers come from `outputs/validation.json` (reproduce with `make validate`), from the test suite, or from the commands named in each entry. Where verification found a defect, the defect and its fix are recorded.

## Data integrity and fidelity (2026-10-28)

- Downloaded `criteo-research-uplift-v2.1.csv.gz` from the Hugging Face mirror and verified its SHA-256 (`2716e1bf…616dc`) and row count (13,979,592) against the constants pinned in `core/data.py`.
- Recomputed the dataset card's key figures on all 13,979,592 rows: treatment ratio 0.850000 (card 0.85), visit rate 0.046992 (card 0.046992), conversion rate 0.002917 (card 0.00292, rounded).
- Confirmed one-sided non-compliance: no control user is ever exposed (control exposure rate 0.0 exactly), which is what makes the complier analysis valid.
- Sample ratio check on all rows: 85.0000% treated, p = 0.999.

## What the full data says, and how the 500k sample compares (2026-10-28)

All 13,979,592 users, streamed in chunks:

| Estimate | Conversion | Visit |
|---|---|---|
| Raw effect (95% CI) | +0.1152 pp (0.1085 to 0.1219) | +1.0342 pp (1.0056 to 1.0629) |
| Relative uplift | +59.4% | +27.1% |
| Covariate-adjusted effect (SE) | +0.1002 pp (0.0034) | +0.7734 pp (0.0131) |
| Effect on exposed users, CACE (95% CI) | +3.196 pp (3.010 to 3.383) | +28.700 pp (27.911 to 29.488) |
| Same, adjusted for the features (95% CI) | +2.827 pp (2.640 to 3.015) | +21.830 pp (21.107 to 22.553) |

- The seeded 500k sample (seed 42) gives +0.115 pp (conversion) and +1.19 pp (visit) raw. The visit estimate sits about two standard deviations above the all-users value (+1.03 pp): ordinary sampling noise, not a bug. The seed was not changed.
- 100 independent random samples of 500,000 users: the 95% interval contained the all-users raw effect in 97% of samples for conversion and 92% for visit (with 100 draws the standard error of a coverage figure is about 2 points). The sample ratio check raised 0 false alarms.

## Randomization is imperfect, a finding (2026-10-28)

- Standardized mean differences between treated and control are small but not zero: largest 0.049 (`f3`), then 0.040 (`f6`) and 0.031 (`f5`) on all users. None exceeds the common 0.1 rule of thumb.
- On the 500k sample a gradient-boosting classifier predicts treatment from the 12 features with held-out AUC 0.5078 (bootstrap 95% CI 0.5041 to 0.5120). Perfect randomization would give 0.5, so the interval rules it out.
- Consequence: the raw and covariate-adjusted effects disagree on all users (visit +1.034 vs +0.773 pp, conversion +0.115 vs +0.100 pp). Both are consistent under perfect randomization, so the gap points to assignment that depends on the features. This fits Criteo's description of the file as several pooled tests, which would give users different treatment probabilities.
- A third, independent method agrees. Cross-fitted propensity weighting (gradient-boosting propensities fitted on one half of a 4,000,000-user random subset and applied to the other, weights stabilized with the Hajek estimator, no weight clipped, propensities between 0.585 and 0.972) gives +0.736 pp on visits (95% CI 0.679 to 0.792) and +0.101 pp on conversions (0.088 to 0.115). It lands within 0.04 pp of the regression-adjusted visit estimate and within 0.001 pp for conversion, and both sit below the raw +1.034 and +0.115 pp. Its standard error treats the propensity as known, which is conservative. In tests it recovers a planted effect that a raw difference overstates, and it agrees with the raw difference under genuine randomization.
- The app and demo therefore show the adjusted estimate next to the raw one, and the explanations no longer call the raw difference simply causal. A passing sample ratio check does not detect this kind of problem.

## The effect on exposed users, corrected for imperfect randomization (2026-11-09)

- The raw complier estimate divides the raw intent-to-treat effect by the raw exposure share. The section above shows the raw effect is too high because assignment depends on the features, so the raw CACE inherited that bias. This was found in an external review and is corrected here.
- `adjusted_complier_effect` adjusts both parts for the features with the same Lin interacted regression and takes their ratio. The delta-method interval uses the HC1 covariance of the two coefficients, which share one design matrix. `make validate` computes it on all rows in chunks (`full_adjusted_cace`), and a test checks the chunked and direct versions agree.
- On all 13,979,592 users the adjusted exposure share is 3.543% against 3.604% raw, and the CACE is +21.83 pp on visits (95% CI 21.11 to 22.55) against +28.70 raw, and +2.83 pp on conversions (2.64 to 3.02) against +3.20. The visit estimate falls by about a quarter, in line with the intent-to-treat effect.
- In a simulation where assignment and exposure both depend on a feature that also drives the outcome (200 runs), the raw estimate is biased upward and the adjusted interval covers the planted effect at the nominal rate (`tests/test_extensions.py`). With no covariates the adjusted estimate equals the raw one exactly.
- Until 2026-12-22 the language-model tool `complier_effect` returned the raw figure. It now leads with the adjusted one (last section).

## Correctness of the statistics code (2026-10-28)

Simulation, 2,000 runs unless noted (`core/validate.py`):

- Effect confidence interval coverage 94.5% (nominal 95%). Relative-uplift interval coverage 94.3%. Type I error of the two-proportion test 4.6% (nominal 5%).
- Benjamini-Hochberg across 10 null segments, 300 runs: family-wise false positives 5.3%, mean 0.057 false discoveries per run.

Equivalence and known-answer tests (`tests/`):

- The z-statistic and p-value equal `statsmodels.proportions_ztest`.
- The regression-adjusted estimate, its HC1 robust standard error and p-value equal `statsmodels` OLS to 1e-9.
- `required_sample_size(0.5, absolute_lift=-0.1)` returns the textbook 388 users per arm. The JavaScript calculator on the demo page returns the same integers as the Python function on five parameter sets (`tests/test_demo_power_js.py`).
- A simulation of 400 experiments at the computed sample size must reject between 74% and 86% of the time for a nominal 80% power. The test enforces that band.
- Over 300 simulated experiments the complier-effect interval must cover the true effect between 91% and 99% of the time (the test enforces that band), and the naive exposed-versus-control contrast must overstate the true effect in that simulation.
- Qini curves reproduce a hand-computed four-user example exactly (coefficient 0.75), the targeting policy reproduces a hand-computed profit table, and its break-even cost equals value times the all-users effect.
- The covariate balance check flags a planted assignment leak (AUC above 0.6, the leaking feature identified) and passes a properly randomized sample.

## Defects found by verification, and fixed

- **Sample size 0 silently became the default** (`sample_size or default`). Found by a bounds test. It is now rejected.
- **Policy scale was understated by the treated share.** A Qini curve counts incremental responses per treated-sized population. The profit curve now divides by the treated share. The test asserting break-even cost equals value times the effect would catch a regression.
- **Unadjusted standard error used a binary-outcome formula** inside the regression-adjustment comparison. Replaced by a Welch standard error valid for any outcome.
- **Quantile segmentation collapsed for 7 of 12 features** because one value holds 82% to 99% of users. Dominant values now get their own segment (`is_atom`) and the rest are binned by quantiles.
- **nginx rate limiting returned HTTP 503 for Streamlit's lazily loaded JavaScript chunks** (109 rejected requests in one page load), which broke the chat input. Static assets are now exempt and the limit is raised. CI repeats 300 parallel asset requests and fails on any non-200.
- **Two earlier overstatements were corrected before publication**: a claim that nearly all conversion gain sits in the top 10% of ranked users (it is 75%), and a dataset caveat missing from the first README (pooled tests, non-uniform subsampling, CC BY-NC-SA licence).

## Deployment verification (2026-10-28)

- Built the image with hash-verified installs and a passing `pip-audit --strict` stage. Trivy image scan: 0 HIGH or CRITICAL findings. hadolint and Trivy configuration scan clean. All base images are pinned by digest.
- Ran the stack with the real llama.cpp container and the Qwen3 4B model through nginx: non-root users, empty capability set, read-only root filesystems, `no-new-privileges`, an `internal` network with no DNS or internet egress from the app and the model server, and the published port bound to `127.0.0.1`.
- Drove the running UI in a real browser (Playwright) across every tab, including a real question to the model that selected `targeting_policy` with the right arguments.

## Language-model evaluation

Real Qwen3-4B-Instruct-2507 Q4_K_M on llama.cpp, CPU only, 61 questions (`evals/tool_selection.json`).

- Tool choice: 93.4% (57 of 61) in each of three runs (`evals/results_3runs.json`) and in the final run (`evals/results.json`). Argument accuracy was 96.7% and every question was answered.
- Grounding with the final checker: 72.1% of answers have every number traceable to a tool result. Earlier runs with a stricter checker scored 64% to 71%. The checker was then corrected after review to read numbers inside segment labels and to accept scientific notation rounded to one digit. The evaluation was rerun with stored traces.
- Failures found: four questions answered without calling a tool, 10-fold unit errors ("192 basis points" for 19.2, "+51.7%" for +5.17 pp), an addition error (99,999 for 100,000), and two answers quoting the +59% example from the system prompt. That example was then replaced by a neutral value. The CI run on the new prompt (synthetic data, one run on GitHub's runner) scored 91.8% right tool, 95.1% right arguments and 73.8% fully grounded, within two points of the local run on each metric.
- Limits: three answers (134 to 576 seconds) were slowed by a concurrent test run, so latency is not clean for them.

## Limits of this validation

- No live intervention, no out-of-time holdout and no second dataset were used. The Qini and policy results describe held-out users from the same pooled file.
- The complier analysis assumes the ad affects users only through exposure. This cannot be tested from the data.
- The targeting profit is a scenario with assumed value and cost, not a measured return.
- The targeting share used to be chosen on the same held-out users its profit was measured on, which made the profit optimistic. It is now chosen on the training users, scored out of fold (5 folds), and paid for on the held-out users. On the default sample (500,000 rows, seed 42, value 30, cost 0.05) the share moved from 10.5% to 11.8% and the profit per million users from 21,691 to 20,900 (95% CI 5,486 to 35,620, from 2,000 resamples instead of 100, because with 100 the limits moved by about 1,900 from seed to seed). An earlier split-half check, which picked the share on one half of the holdout and scored it on the other, lost about 20% (22,884 against 18,389). It worked with half the users, so it overstated the problem. The share is still not sharply identified: three other fold splits chose 7.0%, 9.8% and 12.2% and earned 19,825 to 20,666. The profit interval covers sampling noise at the chosen share, not the choice of share. The stored language model evaluation in `evals/` was recorded before this change, so its targeting answers quote the old rule.
- The language-model evaluation has 61 questions and 3 runs. It indicates behaviour and is not a benchmark.

## Grounding repair, built and not yet evaluated (2026-11-09)

- The grounding check used to flag numbers and leave the answer as written. `LLAMA_GROUNDING_REPAIR=1` now gives a flagged answer one rewrite that names the numbers to remove. If the rewrite is still flagged, the answer is replaced by the code-written explanation from `app/fallback.py`. Three tests drive these paths with a mocked server, including that the mode is off by default.
- A test of the fallback path found a false flag in the checker. The code-written explanation says "significant at the 5% level", and the checker did not know that a confidence level of 0.95 implies 5%. It now does, and only for results that carry a confidence level. Rescoring the stored `evals/results.json` traces with the new checker leaves the grounded rate at 72.1%. `evals/results_3runs.json` stores no traces and cannot be rescored.
- No real-model numbers exist for the repair mode yet. Building llama.cpp locally was not possible in the session that wrote it. The weekly LLM workflow now runs a second, ungated pass with the mode on and uploads `evals/ci-results-repair.json`. The default stays off until those results are read, so the published evaluation still describes what ships.

## Grounding repair, first real-model result (2026-11-09)

The weekly LLM workflow ran both passes on the same runner with the real Qwen3 4B model, synthetic data, one run each (run 42688577028). Repair off: tool choice 93.4%, arguments 95.1%, answered 100%, grounded 73.8%, median 31.8 seconds. Repair on: tool choice 93.4%, arguments 95.1%, answered 100%, first drafts grounded 78.7%, final answers grounded 100%, 13 answers rewritten, 4 of them replaced by the code-written explanation, median 33.4 seconds. The first-draft rate differs from the repair-off rate because the model's sampling varies between passes. Repair removed every ungrounded number at a cost of about 1.6 seconds per answer, and did not change tool choice. The cost is that 4 of 61 answers became the plainer code-written text. One run on synthetic data is indicative, not a benchmark.

## Grounding repair switched on by default (2026-11-10)

On the result above the owner chose to switch repair on. `Settings.grounding_repair` now defaults to true and `LLAMA_GROUNDING_REPAIR=0` turns it off. The weekly workflow now gates on the default and runs an ungated pass with repair off for comparison. Making it the default exposed a bug in the first version: the agent loop granted one extra tool round whenever repair was enabled, even when nothing was repaired, so a model that never answered got one round more than its cap. The extra round is now added only when a repair happens, and a test pins it. The published local evaluation (72.1% grounded, 3 runs, real data) was run without repair and is kept as recorded.

## Qini scores corrected for imperfect randomization, design fixed before the run (2026-11-14)

Written before any corrected score was computed. The effect estimates on the full file are corrected for the fact that assignment is slightly predictable from the features. The Qini curves, the learner comparison and the targeting policy still use raw outcomes. This section fixes how the correction is applied and read.

- **Data and split.** The default sample (500,000 rows, seed 42), the same stratified 70/30 split, the T-learner at its current settings (`max_iter` 100). Outcomes: conversion and visit.
- **Corrected score.** On the held-out 30%, doubly robust scores built from cross-fitted nuisance models. Five folds. The nuisance models are a classifier per arm for the outcome and a classifier for assignment, all `HistGradientBoostingClassifier` with `max_iter` 100 and the sample seed. The propensity is clipped to 0.01 and 0.99. The score of a user is mu1 minus mu0 plus the treated residual over the propensity minus the control residual over one minus the propensity.
- **Corrected Qini curve.** Users ranked by the model's uplift score. The curve is the running sum of corrected scores times the treated share of the held-out users, so it has the same units as the raw curve. The coefficient is the area under it minus the area under the random line, as for the raw curve.
- **Interval.** 200 bootstrap resamples of the held-out users with the scores held fixed, as the raw interval. The nuisance models are not refitted inside the bootstrap, so the interval omits their uncertainty. It is said so in the README.
- **Reported.** The raw and the corrected Qini coefficient with their intervals for both outcomes, and the corrected minus the raw coefficient.
- **How it is read.** If the raw coefficient lies outside the corrected interval, or the reverse, the imbalance matters for the model evaluation and the README says so. If each lies inside the other's interval, the README says the correction does not change the evaluation at this sample size. Nothing is retuned after the run, and the learner comparison and the policy keep their raw version until this result is known.
- **Not done here.** A corrected learner comparison, a corrected policy value and any change to a tool description or to `SYSTEM_PROMPT`. Changing those would require rerunning `make eval`.

### Result of the corrected Qini evaluation (same day)

`python -m core.dr_scores` ran once as designed on the default sample (`outputs/dr_qini.json`).

| Outcome | Raw coefficient (95% CI) | Corrected coefficient (95% CI) | Corrected minus raw |
|---|---|---|---|
| Visit | 531.0 (386.1 to 677.0) | 376.8 (234.9 to 517.4) | -154.2 |
| Conversion | 48.7 (10.7 to 86.1) | 31.0 (-19.8 to 90.0) | -17.7 |

- **Visit.** The raw coefficient lies outside the corrected interval and the corrected one lies outside the raw interval. By the rule fixed above, the imbalance matters for the model evaluation. The corrected coefficient is 29% lower and its interval still excludes zero.
- **Conversion.** Each coefficient lies inside the other's interval, so the rule reads the difference as not established at this sample size. The corrected interval is wide and includes zero, which the raw interval did not.
- The corrected interval holds the nuisance models fixed and is narrower than the true uncertainty. Corrected scores are noisier than raw ones because of the inverse propensity terms, so a wider interval is expected even without bias.
- Tests: hand-computed scores, the propensity clip, recovery of the average effect and of an oracle Qini under imbalanced assignment in a simulation, units equal to the raw curve when assignment is random, and the exact dependence of a user's score on its own outcome.
- Not changed: the learner comparison, the targeting policy, every tool description and `SYSTEM_PROMPT`. `make eval` was not rerun because nothing the model reads changed.


## Sequential testing replay, design fixed before it was run (2026-11-15)

Written before any replay was run on the real file. The design below is the full design of the replay.

**Question.** If someone had watched a test every day, how often would each stopping rule have declared a winner that was not there, and what does each honest rule cost in sample?

**Data.**

- Pool: every control row of the full Criteo file, about 2.1 million of the 13,979,592 rows. It is streamed in chunks, keeps rows with `treatment == 0`, and is cached as `data/cache/criteo_control_pool.parquet`. The default sample of 500,000 rows and the default seed 42 do not change for any existing result.
- Primary outcome: `visit`. Secondary outcome: `conversion`, reported in the same tables.
- An experiment is a draw of 2 times `n_arm` rows from the pool without replacement. The first half is arm A and the second half is arm B. Rows arrive in the drawn order. The file has no timestamps, so arrival order is random by construction.
- Covariate for CUPED: the file has no pre-period outcome. The covariate is a model prediction of the outcome from the twelve features. It is fitted on a fixed 20% of the pool (row index modulo 5 equal to 0). Experiments draw only from the other 80%.
- Data source labels: null experiments carry `criteo`. Experiments with an injected effect carry `constructed`. Tests carry `synthetic`.

**Rules compared.** All at a two-sided level of 0.05 on the difference in means.

| Rule | What it does |
|---|---|
| `fixed` | One test at the planned end. The reference. |
| `peek` | The fixed-horizon z test at every look. Stops at the first p below 0.05. |
| `bonferroni` | The same test at level 0.05 divided by the number of looks. |
| `pocock` | Group sequential, constant boundary. |
| `obf` | Group sequential, O'Brien-Fleming boundary through Lan-DeMets spending. |
| `msprt` | Mixture sequential probability ratio test with a normal mixing distribution. Valid at any number of looks. |

Each rule is run without adjustment and with the CUPED-adjusted outcome.

**Grid.**

- `n_arm` is 50,000.
- Looks: 5 equally spaced, 20 equally spaced, and 200 equally spaced (every 250 users per arm, standing in for continuous monitoring).
- Replications: 5,000 null experiments with seeds derived from `numpy.random.SeedSequence(42).spawn(5000)`.
- Injected effects: relative lifts of 2%, 5% and 10% on the visit rate, 2,000 replications each. The injection turns a zero into a one in arm B with the probability that gives the stated lift exactly in expectation.
- `msprt` mixing variance: the squared absolute effect that the fixed test at `n_arm` detects with 80% power, computed by `core.power`. It is fixed before the run and not tuned.

**Expectations.**

- Q1. `fixed` has a false positive rate between 4.4% and 5.6% on the null experiments. The band is 5% plus or minus two Monte Carlo standard errors at 5,000 replications.
- Q2. `peek` has a false positive rate above 12% at 5 looks, above 20% at 20 looks and above 30% at 200 looks.
- Q3. `pocock` and `obf` are between 4.4% and 5.6% at 5 and at 20 looks.
- Q4. `msprt` is at or below 5.6% at every number of looks, and below 5% at 200 looks.
- Q5. `bonferroni` is at or below 5.6% and below `obf` in power at every injected lift.
- Q6. At the 5% lift, `obf` stops before the planned end in more than half of the experiments, and its average sample is smaller than the fixed sample.
- Q7. Among experiments that stop early for a winner at the 5% lift, the average estimated lift is above the true lift for `peek`, `pocock` and `obf`.
- Q8. The variance saving of the CUPED-adjusted `visit` outcome is within 3 percentage points of 19.5%. That figure is one minus the squared ratio of 0.000131255 to 0.000146316, the adjusted and unadjusted standard errors of the visit effect in `outputs/validation.json`. The covariate model is a logistic regression on the twelve features with default settings. A saving outside the band is reported as a failed expectation in either direction.
- Q9. No prediction on whether CUPED changes any false positive rate. Reported either way.

**What counts.** Each expectation is graded passed or failed by its own rule from `outputs/sequential.json`. Nothing is rerun with other settings after the first run. A failed expectation is reported in the README next to the passed ones.

**Not claimed.** That arrival order resembles real traffic. That results transfer to a metric with a heavy tail. That the pool is a random sample of anything beyond the Criteo control group.

**Grading scope, added before the first run (2026-11-15).** Q1 to Q7 are graded on the primary outcome `visit` without adjustment, at every number of looks named in the expectation, and an expectation passes only if it holds at all of them. Q6 and Q7 are graded at 5, 20 and 200 looks. Q5 compares power at 5, 20 and 200 looks and at all three lifts. Q8 uses the mean over the null experiments of one minus the squared ratio of the CUPED-adjusted to the raw standard error at the planned end. The conversion outcome and the CUPED-adjusted rules appear in the tables and are not graded, except in Q8 and Q9. The CUPED coefficient and centering value are fitted once on the holdout fifth and are fixed numbers during an experiment, so an adjusted look depends only on the rows seen so far. The relative lift estimated at a stop is the difference at that look divided by the pool rate of the outcome. For the `fixed` rule the planned end is the only look. For the single real replay of work package 4, arms are unequal, information fractions come from the inverse squared standard error at each look, and the mixing variance uses the control rate and the 85% treated share.

## Sequential testing replay, result (2026-11-15)

Run once with `make sequential` on the design fixed above (design commit `25b64f3`, grading scope added before the run). The pool had 2,096,937 control rows. Nothing was rerun with other settings. One earlier launch of the same command was stopped before it wrote any result, after warnings showed that a zero estimated variance produced a not-a-number value in the mixture test. The code was fixed and a test added, and the full run was then made. Numbers come from `outputs/sequential.json` and are pinned by `tests/test_sequential_readme.py`.

- Q1. Passed. `fixed` rejects 5.36% of 5,000 null experiments. The band was 4.4% to 5.6%.
- Q2. Passed. `peek` rejects 14.7% at 5 looks, 25.5% at 20 looks and 43.2% at 200 looks. The floors were 12%, 20% and 30%.
- Q3. Failed. `pocock` rejects 5.26% at 5 looks and 5.26% at 20 looks. `obf` rejects 5.66% at 5 looks and 5.50% at 20 looks. The 5 look value of `obf` is above the 5.6% band by 0.06 percentage points. The Monte Carlo standard error is about 0.3 points, so this is a small miss, and the rule as written says failed.
- Q4. Passed. `msprt` rejects 0.72%, 1.20% and 1.72% at 5, 20 and 200 looks. It is far below 5%, which is the price of validity at any number of looks.
- Q5. Passed. `bonferroni` rejects 3.52%, 1.86% and 0.38% at 5, 20 and 200 looks. Its power is below `obf` in all nine combinations of looks and lifts. At the 5% lift and 20 looks it is 13.2% against 31.0%.
- Q6. Failed. At the 5% lift `obf` stops before the planned end in 20.0%, 28.3% and 30.3% of experiments at 5, 20 and 200 looks, never more than half. Its average sample is below the fixed 50,000 per arm (46,875, 45,829 and 45,578), so only the second half held. The test has only about 33.3% power at that lift and size, so most experiments never reach a boundary.
- Q7. Passed. Among early winners at the true 5% lift, the average estimated lift was 12.1%, 15.1% and 24.1% for `peek`, 13.4%, 16.0% and 21.5% for `pocock`, and 11.3%, 10.8% and 10.8% for `obf`, at 5, 20 and 200 looks.
- Q8. Failed. The variance saving of the CUPED-adjusted visit outcome is 23.6% against the reference 19.5%. It is 4.1 percentage points above, outside the 3 point band. The cause was not investigated. The covariate model hit the default iteration limit of the logistic regression and emitted a convergence warning, and the settings were not changed. The saving for conversion is 9.5%.
- Q9. Not graded. CUPED changes no false positive rate by more than 0.8 percentage points for any rule and number of looks on `visit`. It raises power. At the 5% lift and 20 looks, `fixed` goes from 33.3% to 40.7% and `obf` from 31.0% to 37.9%.

**One real replay, an illustration and not a result.** The real treated versus control test on the default 500,000 sample, in a random arrival order with seed 42, at 20 equally spaced looks. The final visit estimate is +1.19 pp (95% CI 1.04 to 1.34). The table is in the README. The effect is large, so every rule stops early.

**Limits.** Arrival order is random, so there is no weekday or novelty pattern. One dataset and one family of rare binary outcomes. The covariate is a model prediction and not a pre-period outcome. Experiments share users across replications, so the Monte Carlo intervals are slightly too narrow. The `fixed` rule rejects 5.36% and not 5.00%, which is within about one and a quarter Monte Carlo standard errors.

## The grounding check reads the sign — 2026-12-22

- The check compared sizes only, so "-0.12 pp" passed for an effect of +0.12 pp. A written sign must now match a tool value with that sign. A dash between two numbers is not read as a sign, and a number without a sign passes as before.
- Directions given in words ("fell by 0.12 pp") are still not checked.
- The stored traces of the 61-question run (`evals/results.json`) were scored again: no answer changed. The live model was not rerun for this entry.

## The language model now reads the adjusted effect on exposed users — 2026-12-22

- The tool `complier_effect` returned the raw estimate, although this file calls the adjusted one the better estimate. Its `itt` and `cace` are now adjusted for the features, and the raw ones follow as `unadjusted_itt` and `unadjusted_cace`. The complier and never-taker rates stay unadjusted, and the app says so.
- `evals/results.json` holds answers from the old tool result, so its recorded answers on exposed users quote raw figures. It was not rerun. The CI evaluation on synthetic data runs with the new result.

## Author names in the commit history — 2026-12-23

The author names in the history of `main` were cleaned on this day, so every commit id from the first changed commit on is new. The files, the order and the dates of every commit are the same, which was checked commit by commit before the change. Commit ids quoted in this repository are the original ones, up to `54c8cde`. They still open on GitHub through the pull requests, which also keep the original push times.
