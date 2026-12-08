"""Phase 6: the agent team. No LLM: every agent is deterministic or a small learned policy.

- orchestrator (`orchestrator.run`): scan -> triage -> fix or escalate -> files for PRs / issues.
- triage (`triage.TriagePolicy`): fix | escalate | skip per finding; a logistic P(real) over
  finding features (including the trained code encoder's probability), then the action with the
  highest expected reward under the judge's table.
- fixer: the verified libcst templates (`faultline.fix`).
- judge (`judge`): programmatic, separate from the policy; applies the rewards (v1) from what the
  verifier and the hidden checks say. Triage uses its reward table, never the hidden checks.
- escalation reporter (`report`): a human-readable report built from the finding's evidence.
Agents write patches, PR bodies and issue reports to disk; they never push or merge (rule 6).
"""
