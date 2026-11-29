# Third-party notices

The scene layouts and simulator integration adapt the [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) task and evaluation code. Copyright (c) 2025 Tianxing Chen (陈天行). See the [original MIT license](licenses/RoboTwin-MIT.txt). The RoboInF modifications select scene initialization and policy rollout, remove expert trajectories and outcome monitors from the participant path, and separate test inputs from judgments.

The [bundled RoboTwin simulator source](third_party/robotwin/README.md) retains its MIT license. SAPIEN, the robot and object assets, and the model servers must be installed separately. OpenPI, OpenWAM, Isaac-GR00T and LingBot-VA are supported through their client interfaces. Their packages, assets and checkpoints remain subject to their respective terms; none are redistributed here.

The optional [episode generator patch](examples/groot/episode-generators.patch) modifies NVIDIA's
[Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/708617f5716c63fc0a327391492ea2b91977ae90)
inference code to pass a separate random generator for each episode. The patch is
provided under the [upstream Apache License 2.0](licenses/Isaac-GR00T-Apache-2.0.txt).
