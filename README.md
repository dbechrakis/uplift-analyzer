# Uplift Analyzer

[![CI](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/ci.yml)
[![LLM evaluation](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/llm-eval.yml/badge.svg)](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/llm-eval.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)

**Did the ad actually cause extra visits? For whom? And is targeting worth the cost?** Incrementality analysis on **13.98 million users** from Criteo's randomized tests, with a local LLM that explains the results in plain language but is never allowed to compute them.

**[Open the interactive explorer](https://dbechrakis.github.io/uplift-analyzer/)** · [Case study](docs/case-study-imperfect-randomization.md) · [Validation record](VALIDATION.md) · [Run it locally](#run-it)

![Overview tab](docs/screenshots/overview.png)

## Findings

- **The ad works, but less than it looks.** The raw effect on visits is **+1.03 pp**. Adjusted for user features it is **+0.77 pp**, because assignment turned out to be slightly predictable (classifier AUC 0.508), even though the standard split check passed. Two independent corrections agree.
- **The real effect hides in the people who saw the ad.** Only 3.6% of treated users were exposed. Among them, the effect on visits is about **+22 pp** (instrumental-variable estimate, adjusted).
- **A model finds the responders.** The top 10% of users by predicted uplift hold 75% of the incremental conversions. Corrected for the assignment imbalance, the conversion evidence gets weaker, and that is reported too.
- **Blanket targeting loses money in a realistic scenario.** At 30 per conversion and 0.05 per contact, targeting everyone loses 15.7k per million users. Targeting the model's top 11.8% earns 20.9k, a share chosen on other users than the ones it is measured on.
- **Peeking is expensive.** Checking a test 20 times and stopping at the first win declares a false winner in about **one experiment in four**. Group sequential rules hold the planned 5%.

## The LLM that cannot make up numbers

A 4B model (Qwen3, local, CPU only) picks one of eleven validated functions. The code computes, and the UI shows the call and its raw output. A grounding check flags any number in the answer that no tool returned, and a repair step rewrites or replaces flagged answers.

| On 61 test questions | Result |
|---|---|
| Right function chosen first | 93.4% |
| Answers fully grounded, before repair | 72.1% |
| Answers fully grounded, with repair on (first run) | 100% |

The errors it caught were real: a tenfold unit slip and the model's own wrong arithmetic. [How the evaluation works](DETAILS.md#llm-evaluation).

## How it works

```mermaid
flowchart LR
    D[(Criteo Uplift v2.1)] --> C[Statistics core:<br/>effects, balance, IV, Qini, policy, power]
    C --> T[Validated tools]
    T --> UI[Streamlit app]
    UI <--> A[Agent loop]
    A <--> M[Local LLM]
    UI --> G[Grounding check]
    C --> P[Static explorer on GitHub Pages]
```

Runs in hardened containers: non-root, read-only, no internet access, digest-pinned images, hash-pinned dependencies and Trivy scans in CI. Zero spend, with open data and no paid APIs.

## Run it

```bash
make install
.venv/bin/python -m core.data --download      # 311 MB, SHA-256 verified
make run                                      # http://localhost:8501
```

No dataset? Pick "Synthetic demo" in the sidebar. The LLM and Docker setup are in [DETAILS.md](DETAILS.md#quick-start).

## Limits

- **Benchmark, not a forecast.** Criteo pooled and sub-sampled several tests, so effect sizes do not predict a real campaign.
- **Adjustment covers observed features only.** Unobserved imbalance would remain.
- **Targeting profit is a scenario** with assumed value and cost, and its interval is wide: 5.5k to 35.6k around 20.9k.
- **A small model can still misread a correct number.** The check catches invented numbers, not wrong interpretations.

## Go deeper

[Full write-up and every table](DETAILS.md) · [Sequential testing method](docs/sequential-method.md) · [Security](SECURITY.md) · [Validation record](VALIDATION.md)

Data: Criteo Uplift dataset, CC BY-NC-SA 4.0, not redistributed here. Diemert, Betlei, Renaudin, Amini. *A Large Scale Benchmark for Uplift Modeling*. AdKDD 2018.

Built by [Dimitris Bechrakis](https://github.com/dbechrakis) · MIT License
