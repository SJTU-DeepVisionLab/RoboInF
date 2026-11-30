"""Exhaustively compare the valid Boolean input domain of both aggregators."""

import json
from itertools import product

import historical_reference as historical
from roboinf_benchmark.checker import spec
from roboinf_benchmark.checker.scoring import group_checks


def verify():
    tasks = {}
    for old_name, groups in historical.TASK_CHECKS.items():
        name = spec.task_name(old_name)
        if name in tasks or spec.TASK_CHECKS[name] != groups:
            raise ValueError(f"{name}: task identity or gate list differs")
        gates = groups[0] + groups[1]
        if len(set(gates)) != len(gates):
            raise ValueError(f"{name}: duplicate gate")
        controls = (
            [{"trace": "wrist_rotation"}, {"trace": "lateral_translation"}]
            if name == "shake_bottle"
            else [{}]
        )
        comparisons = 0
        for values in product((False, True), repeat=len(gates)):
            checks = dict(zip(gates, values, strict=True))
            for control in controls:
                reference = historical.group_checks(old_name, checks, control_spec=control)
                actual = group_checks(name, checks, control_spec=control)
                if actual != reference:
                    raise ValueError(f"{name}: {checks=}, {control=}, {reference=}, {actual=}")
                comparisons += 1
        tasks[name] = {"vectors": 2 ** len(gates), "comparisons": comparisons}
    if tasks.keys() != spec.TASK_CHECKS.keys():
        raise ValueError("Incomplete task coverage")
    return {
        "tasks": tasks,
        "vectors": sum(t["vectors"] for t in tasks.values()),
        "comparisons": sum(t["comparisons"] for t in tasks.values()),
        "disagreements": 0,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
