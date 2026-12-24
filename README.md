# Uplift Analyzer

[![CI](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/ci.yml)
[![LLM evaluation](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/llm-eval.yml/badge.svg)](https://github.com/dbechrakis/uplift-analyzer/actions/workflows/llm-eval.yml)

**Did the ad cause extra visits, for whom, and is it worth the cost?** An analysis of **13.98 million users** from Criteo's randomized tests, with a local language model that explains the results but is never allowed to compute them.

**[Open the interactive page](https://dbechrakis.github.io/uplift-analyzer/)** · [Case study](docs/case-study-imperfect-randomization.md) · [Validation](VALIDATION.md)

[![The page opens with the finding: extra visits, but a quarter fewer than it seemed](docs/page.png)](https://dbechrakis.github.io/uplift-analyzer/)

## Findings

- **The ad works, but less than it looks.** The plain comparison says **+1.03 points** more visits. The two groups were not quite alike, although the standard check passed. Compared like with like it is **+0.77**.
- **Few people saw it.** Only 3.6% of the group meant to see the ad did. Among them the effect on visits is about **+22 points**.
- **A model finds who responds.** The top 10% of users hold 75% of the extra purchases. Corrected for the uneven groups, this evidence is weaker.
- **Showing it to everyone can lose money.** With 30 earned per purchase and 0.05 spent per contact, it loses 15.7k per million users. Showing it to the best 11.8% earns 20.9k.
- **Checking too often misleads.** Look at a test 20 times and stop at the first win, and about **one test in four** with no real effect declares a winner. The right stopping rules hold the planned 5%.

## The language model that cannot make up numbers

A small model on the local machine picks one of eleven checked functions, the code computes, and the model explains. Any number in its answer that no function returned is flagged and repaired.

| On 61 test questions | Result |
|---|---|
| Right function chosen first | 93.4% |
| Answers with every number traced, before repair | 72.1% |
| Answers with every number traced, after repair (first run) | 100% |

## How it works

```mermaid
flowchart LR
    D[(Criteo data)] --> C[Statistics]
    C --> T[Checked functions]
    T --> UI[App]
    UI <--> M[Local LLM]
    UI --> G[Number check]
    C --> P[Public page]
```

It runs in locked-down containers with no internet access, uses open data and costs nothing.

## Run it

```bash
make install
.venv/bin/python -m core.data --download      # 311 MB, SHA-256 verified
make run                                      # http://localhost:8501
```

No dataset? Pick "Synthetic demo" in the sidebar.

## Limits

- **A benchmark, not a forecast.** Criteo mixed and sampled several tests, so the sizes do not predict a real campaign.
- **Only measured differences are corrected.** Hidden ones would remain.
- **The profit is a scenario** with assumed value and cost, and its interval is wide: 5.5k to 35.6k.
- **The number check does not catch a wrong reading** of a correct number.

**Go deeper:** [Full write-up and every table](DETAILS.md) · [LLM evaluation](DETAILS.md#llm-evaluation) · [Sequential testing](docs/sequential-method.md) · [Security](SECURITY.md)

Data: Criteo Uplift, CC BY-NC-SA 4.0, not included here. Diemert, Betlei, Renaudin, Amini, *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018.

Built by [Dimitris Bechrakis](https://github.com/dbechrakis) · MIT License
