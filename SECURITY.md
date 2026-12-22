# Security policy

## Reporting a vulnerability

Please open a private security advisory on GitHub (Security tab, "Report a vulnerability") instead of a public issue.

## Hardening in this repository

* Dependencies are pinned with hashes (`requirements*.txt`, compiled by uv) and installed with `--require-hashes`.
* CI runs `pip-audit`, a Trivy image scan and a Trivy misconfiguration scan, weekly and on every push.
* Containers run as non-root, with `cap_drop: ALL`, `no-new-privileges`, a read-only root filesystem, PID limits and memory limits.
* App and LLM server sit on an internal Docker network with no internet egress. Only nginx is attached to an external network and it publishes to `127.0.0.1` only.
* The LLM cannot execute code or reach the network: it can only pick from six validated, read-only analysis functions.
* GitHub Actions are pinned to commit SHAs and run with read-only permissions.

## Accepted findings

* **CVE-2026-137940, pillow 13.0.0, moderate (accepted 2026-12-22).** A crafted TIFF can crash an `ImageMath` integer division. No fixed version exists yet. pillow is installed only because Streamlit needs it. Neither this repository nor any other installed package uses `ImageMath`, and the app takes no image uploads. `pip-audit` skips this one CVE through `--ignore-vuln` in `ci.yml`, `deploy/Dockerfile` and the `Makefile`. Remove the flags once a fixed pillow is released.

## Scope

This is a local analytics tool for a public research dataset. It has no authentication layer. Keep the published port bound to localhost or put an authenticating reverse proxy in front of it.
