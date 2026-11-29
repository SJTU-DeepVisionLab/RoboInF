# Public checker replay of all 861 historical clear predictions

The [public replay judge at `ca694f8`](https://github.com/SJTU-DeepVisionLab/RoboInF/tree/ca694f81088a5b7871a1b7d6cc9ca075d3af87cd/roboinf_benchmark/checker)
is a port of the historical criteria, not the historical end-to-end program.
We replayed all 861 GR00T `joint14_absolute` predictions from Kit `1dfce0b`
in their released `test` scenes. **Every TR and JR decision matched both
historical records**: 175 TR successes, 54 JR successes, zero disagreements.
There were no missing or duplicate cases and no infrastructure failures.

| Dataset task | Cases | TR (both) | JR (both) | TR differences | JR differences |
| --- | ---: | ---: | ---: | ---: | ---: |
| `open_laptop` | 117 | 10 | 9 | 0 | 0 |
| `place_bottle` | 104 | 28 | 28 | 0 | 0 |
| `place_fan` | 104 | 0 | 0 | 0 | 0 |
| `place_via_divider` | 114 | 44 | 16 | 0 | 0 |
| `press_buttons` | 108 | 15 | 0 | 0 | 0 |
| `shake_bottle` | 104 | 31 | 0 | 0 | 0 |
| `stack_blocks` | 108 | 2 | 1 | 0 | 0 |
| `turn_switch` | 102 | 45 | 0 | 0 | 0 |
| **Total** | **861** | **175** | **54** | **0** | **0** |

For Place Bottle this covers 28 joint successes and 76 failures. For Orient
Fan it covers **only failures**: neither checker passed any of its 104 cases.
Agreement is established for these exact trajectories, not for all possible
trajectories, other checkpoints or `test_random`. This replay is separate from
both the [Boolean equivalence check](../../checker-boolean-equivalence/)
and the [160 fresh Kit/native rollouts](../../groot-kit-native-review/).

## Verify offline

The only inputs sent to the judge were [these archived policy predictions](predictions/)
and the released simulator data. The historical judgments were used for
comparison, not as physics evidence. Each gzip file holds one task's original
single-case JSONL files, concatenated in case-ID order; each uncompressed line,
**including its newline**, hashes to the corresponding pre-existing
[`kit.jsonl`](../kit.jsonl) entry. [receipts.jsonl](receipts.jsonl) is the
concatenated raw stdout from the public judge, not an export of the historical
results. [comparison.json](comparison.json) gives per-task counts for both
checkers and lists any case with a disagreement.

From this report directory run:

```sh
python3 verify.py > verified.json && diff -u comparison.json verified.json
```

This checks all prediction hashes, identities, clear-domain coverage and both
judgment fields against `kit.jsonl` and [`internal-native.jsonl`](../internal-native.jsonl).
It exits nonzero on incomplete coverage, a broken hash or a disagreement.
Add `--cases /path/to/RoboInF-4K/evaluation/test-cases.jsonl` to also validate
the task assignment against the [pinned public release](https://huggingface.co/datasets/JGuo666/RoboInF-4K/tree/1893df2369cd9316f4ef56928252ae309d90471d).
The offline verifier needs Python 3.9+; it does not simulate physics.

## Replay a positive Place Bottle case

From this report directory, extract the exact bytes of a successful case:

```sh
gzip -dc predictions/place_bottle.jsonl.gz | grep -F '"case_id":"0a1a1d0635b310c49349c860"' > one-case.jsonl
sha256sum one-case.jsonl
# 38e11a89e33a18161a8502c0782c5e6320b6ddb28ec2bed274db006993e17eb9
```

In the [provisioned simulator environment](../../groot-kit-native-review/reproduce.md),
point `ROBOINF_SRC` to the judge checkout at `ca694f8`, `DATA` to the released
dataset, and `ROBOTWIN` to the matching bundled runtime with its assets:

```sh
PYTHONPATH="$ROBOINF_SRC" python -m roboinf_benchmark.checker.replay \
  --data "$DATA" --robotwin "$ROBOTWIN" one-case.jsonl > replay.json
```

Both `task_success` and `instruction_success` should be `true`. The full job
used the same one-case command per prediction, the native action limit and
250 passive physics steps. It executed 497,100 recorded actions across eight
A100 GPUs (eight concurrent processes per GPU). No policy inference or new
training was needed.
