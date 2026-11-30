# AIOps Incident Copilot

Work-in-progress starter for deterministic incident triage. Uses synthetic telemetry only; no LLM or production integration yet.

## Run

`python projects/aiops-incident-copilot/triage.py`

## Architecture

```mermaid
flowchart LR
 A[Telemetry CSV] --> B[Threshold rules] --> C[Ranked incident signals]
```

Next: labeled evaluation, retrieval over runbooks, grounded explanations, API and tests.
