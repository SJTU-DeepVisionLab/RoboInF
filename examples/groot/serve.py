"""Serve a locally provisioned RoboInF GR00T checkpoint for one active episode."""

import argparse
from uuid import uuid4

import numpy as np


class RoboInFEndpoint:
    """Translate the released client wire format into the training modalities."""

    def __init__(self, policy, seed):
        self.policy = policy
        self.seed = seed

    def reset(self, options=None):
        import torch

        seed = (options or {}).get("policy_seed", self.seed)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected a uint32 policy seed")
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        return {"policy_seed": seed}

    def get_action(self, observation, options=None):
        return self.infer(observation, 1)

    def infer(self, observation, size, options=None):
        video = observation["video"]
        state = {}
        for side in ("left", "right"):
            group = np.asarray(observation["state"][side + "_arm"])
            if group.shape != (size, 1, 7):
                raise ValueError(f"Expected one {side} arm observation (six joints and gripper)")
            state[side + "_arm"] = group[..., :6]
            state[side + "_gripper"] = group[..., 6:]
        inputs = {
            "video": {"head": video["front"], "left_wrist": video["left_wrist"],
                      "right_wrist": video["right_wrist"]},
            "state": state, "language": observation["language"],
        }
        actions, info = self.policy.get_action(inputs, options=options)
        result = {}
        for side in ("left", "right"):
            joints, grip = actions[side + "_arm"], actions[side + "_gripper"]
            if joints.shape != (size, 40, 6) or grip.shape != (size, 40, 1):
                raise ValueError("Expected 40 decoded absolute targets")
            result[side + "_arm"] = np.concatenate((joints, grip), axis=-1)
        return result, info


class SharedEndpoint(RoboInFEndpoint):
    """One weight copy; each opaque handle owns one diffusion noise stream."""

    def __init__(self, policy, seed, max_batch_size, device="cuda:0"):
        super().__init__(policy, seed)
        self.generators = {}
        self.device = device
        self.max_batch_size = max_batch_size

    def reset(self, options=None):
        import torch

        if not options or options.get("session_protocol") != 1:
            raise ValueError("Use the session-aware GR00T client for this endpoint")
        seed = options.get("policy_seed", self.seed)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected a uint32 policy seed")
        if len(self.generators) >= 256:
            raise RuntimeError("Too many unclosed episodes")
        key = uuid4().hex
        self.generators[key] = torch.Generator(device=self.device).manual_seed(seed)
        return {"policy_seed": seed, "episode": key}

    def end_episode(self, episode):
        del self.generators[episode]
        return {}

    def get_action(self, observation, options=None):
        return self.get_actions([(options or {})["episode"]], [observation])[0], {}

    def get_actions(self, episodes, observations):
        n = len(episodes)
        if not 1 <= n <= self.max_batch_size or len(observations) != n or len(set(episodes)) != n:
            raise ValueError("Expected one observation per distinct active episode")
        generators = [self.generators[k] for k in episodes]
        first = observations[0]
        batch = {
            group: {k: np.concatenate([o[group][k] for o in observations]) for k in first[group]}
            for group in ("video", "state")
        }
        batch["language"] = {k: [o["language"][k][0] for o in observations] for k in first["language"]}
        actions, _ = self.infer(batch, n, {"episode_generators": generators})
        return [{k: a[i:i + 1] for k, a in actions.items()} for i in range(n)]


def main():
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.policy.server_client import PolicyServer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shared", action="store_true", help="Use session-isolated noise (requires the pinned inference patch)")
    parser.add_argument("--max-batch-size", type=int, default=1)
    args = parser.parse_args()
    policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, args.checkpoint, device="cuda:0", strict=True)
    if not 1 <= args.max_batch_size <= 256 or (not args.shared and args.max_batch_size != 1):
        parser.error("Batch size must be 1..256 and batching requires --shared")
    if args.shared:
        if not getattr(policy.model.action_head, "supports_episode_generators", False):
            parser.error("Apply examples/groot/episode-generators.patch to the pinned Isaac-GR00T source")
        endpoint = SharedEndpoint(policy, args.seed, args.max_batch_size)
        with PolicyServer(endpoint, port=args.port, host="127.0.0.1") as server:
            server.register_endpoint("end_episode", endpoint.end_episode)
            server.register_endpoint("get_actions", endpoint.get_actions)
            server.run()
    else:
        PolicyServer.start_server(RoboInFEndpoint(policy, args.seed), port=args.port, host="127.0.0.1")


if __name__ == "__main__":
    main()
