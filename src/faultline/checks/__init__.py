"""Phase 5: a custom test suite at the most vulnerable points, each test with its reason.

`criticality` ranks graph nodes; `generate` writes check specs from the data contract, the profile
and the findings; `mutation` proves each check (it must pass on clean data and fail on the fault
it guards) and drops the ones that never fail; `budget` keeps the highest-risk checks; `emit`
writes checks.yaml plus a pytest file; `run` evaluates checks on (sampled) data.
"""
