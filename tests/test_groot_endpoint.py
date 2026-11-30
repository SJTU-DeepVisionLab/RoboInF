import unittest
from unittest.mock import Mock

import numpy as np

from examples.groot.serve import RoboInFEndpoint, SharedEndpoint


class EndpointTest(unittest.TestCase):
    def test_shared_noise_interleaving_and_batch_order(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires the optional model environment")

        class Policy:
            def get_action(self, obs, options):
                noise = np.stack([torch.randn((40, 7), generator=g).numpy()
                                  for g in options["episode_generators"]])
                return {s + k: noise[..., sl] for s in ("left", "right")
                        for k, sl in (("_arm", slice(0, 6)), ("_gripper", slice(6, 7)))}, {}

        shared = SharedEndpoint(Policy(), 0, 2, device="cpu")
        obs = {"state": {s + "_arm": np.zeros((1, 1, 7)) for s in ("left", "right")},
               "video": {k: np.zeros((1, 1, 1)) for k in ("front", "left_wrist", "right_wrist")},
               "language": {"annotation.human.task_description": [["open"]]}}
        a, b, ref = [shared.reset({"session_protocol": 1, "policy_seed": seed})["episode"]
                     for seed in (3, 7, 3)]
        for ids in ([a, b], [b, a]):
            measured = shared.get_actions(ids, [obs, obs])[ids.index(a)]["left_arm"]
            expected = shared.get_actions([ref], [obs])[0]["left_arm"]
            np.testing.assert_array_equal(measured, expected)
        with self.assertRaises(ValueError):
            shared.get_actions([a, a], [obs, obs])
        shared.end_episode(a)
        with self.assertRaises(KeyError):
            shared.get_actions([a], [obs])

    def test_state_packing_and_absolute_targets(self):
        policy = Mock()
        actions = {side + key: np.full((1, 40, n), i + offset)
                   for i, side in enumerate(("left", "right"))
                   for key, n, offset in (("_arm", 6, 0), ("_gripper", 1, 2))}
        policy.get_action.return_value = actions, {}
        joints = np.arange(14).reshape(1, 1, 14)
        video = {key: object() for key in ("front", "left_wrist", "right_wrist")}
        obs = {"video": video, "language": {"annotation.human.task_description": [["open"]]},
               "state": {"left_arm": joints[..., :7], "right_arm": joints[..., 7:]}}
        packed, _ = RoboInFEndpoint(policy, 0).get_action(obs)
        transformed = policy.get_action.call_args.args[0]
        self.assertIs(transformed["video"]["head"], video["front"])
        self.assertEqual(set(transformed["state"]), set(actions))
        np.testing.assert_array_equal(transformed["state"]["right_gripper"], joints[..., 13:])
        np.testing.assert_array_equal(packed["left_arm"][0, 0], [0] * 6 + [2])
        np.testing.assert_array_equal(packed["right_arm"][0, 0], [1] * 6 + [3])
