"""Phase 3b fixer: deterministic libcst rewrites for tier-1 findings, each one verified.

`templates` holds one rewrite per rule; `fixer.propose` applies the one for a finding and returns
a Patch (new code, unified diff, explanation); `verify` re-parses and re-scans: the target finding
must be gone and nothing new may appear. No LLM. Anything without a template, or whose patch
fails verification, is escalated by the agents (Phase 6). Python files only: notebooks are
escalated with the suggested fix, since rewriting cells changes a file the author edits by hand.
"""
