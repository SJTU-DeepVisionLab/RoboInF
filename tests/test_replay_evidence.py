import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from roboinf_benchmark.checker import judgment_record, replay
from roboinf_benchmark.contracts import JOINT


class ReplayEvidenceTest(unittest.TestCase):
    def test_optional_export_can_be_rescored_without_simulation(self):
        class Episode:
            dt, step_limit, action_steps, physics_steps = 0.004, 1, 0, 0
            clock = SimpleNamespace(on_step=None)

            def advance(self, n):
                for _ in range(n):
                    self.physics_steps += 1
                    self.clock.on_step(self.physics_steps)

            def execute(self, *_):
                self.action_steps += 1
                self.advance(2)

            settle = advance

            def observe(self):
                pass

            def close(self):
                pass

        class Recorder:
            def __init__(self, episode, instruction):
                self.samples = []
                self.capture(0)

            def capture(self, step):
                self.samples.append({"physics_step": step, "time_sec": step * Episode.dt})

            def finish(self):
                return {"samples": self.samples, "dt": Episode.dt,
                        "control_spec": {"stack_order": ("red", "blue", "green")},
                        "placement_events": [],
                        "native_final": {"checks": dict.fromkeys(
                            ("blocks_in_matching_bins", "blocks_on_table", "both_grippers_open", "sort_stable"), False)}}

        case = {"task": "stack_blocks", "case_id": "example", "scene_id": "scene", "instruction": "sort"}
        raw = json.dumps({**case, "domain": "test", "action_spec": JOINT.name,
                          "action_count": 1, "actions": [[0] * 14]}).encode()
        suite = {("stack_blocks", "scene"): {}}, {"example": case}
        with tempfile.TemporaryDirectory() as tmp, patch.object(replay, "load_suite", return_value=suite), \
                patch.object(replay, "environment_factory", return_value=lambda *_: Episode()), \
                patch.dict(replay.RECORDERS, {"stack_blocks": Recorder}):
            path = Path(tmp) / "audit.json"
            receipt = replay.replay(raw, "", "")
            self.assertFalse(path.exists())
            self.assertEqual(receipt, replay.replay(raw, "", "", evidence_path=path))
            evidence = json.loads(path.read_bytes())
            self.assertEqual(len(evidence["samples"]), 253)
            self.assertEqual({**judgment_record(evidence), "prediction_sha256": evidence["prediction_sha256"]}, receipt)
            with self.assertRaises(FileExistsError):
                replay.replay(raw, "", "", evidence_path=path)
