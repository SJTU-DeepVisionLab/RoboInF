# Exact agreement of the Boolean aggregation layer

Given the **same named Boolean measurements**, do the historical and public
checkers return the same task success (TR), instruction success (JR) and
diagnostics? Yes, for every valid Boolean input to this layer on all eight
tasks: **9,152 gate vectors; 17,344 comparisons; zero disagreements**.
Shake Bottle has two instruction branches that affect its diagnostics.
Place Bottle covers all 32 gate vectors and Orient Fan all 64, including
successful outcomes. These are logical inputs, not physical success examples.

From a RoboInF checkout with the package dependencies installed, run:

```sh
PYTHONPATH=. python reports/checker-boolean-equivalence/verify.py
```

The verifier enumerates each task's Boolean Cartesian product, checks that
the gate names and groups match, and compares the complete return dictionaries.
It stops at the first difference. Compare its output with [result.json](result.json).
The [historical reference](historical_reference.py) contains only the original
gate table, exception type and `group_checks` function, extracted verbatim
from the internal checker locked by metric-spec SHA-256
`8f04c1f98acc5f0488104d7846c7bb23dcfeee5b09148604dc675d4290d90c6f`.
It is a review fixture, not an alternative runtime. The candidate is the
installed public scorer from the checkout (measured source: `ca694f8`).

This is **not an end-to-end equivalence proof**. It does not establish that
simulator replay, numeric thresholds, contact detection or event recorders
produce the same measurements from the same actions. Malformed-input behavior
is not part of this claim. The separate [full 861-case physical replay](../groot-clear-861/public-replay/)
found zero TR or JR disagreements on the archived GR00T clear predictions.
Those trajectories are not counted in the Boolean comparison.
