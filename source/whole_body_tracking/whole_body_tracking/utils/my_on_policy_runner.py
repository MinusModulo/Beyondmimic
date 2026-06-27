import os

from rsl_rl.env import VecEnv
from rsl_rl.runners.on_policy_runner import OnPolicyRunner

from isaaclab_rl.rsl_rl import export_policy_as_onnx

import wandb
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx


def _get_policy(runner: OnPolicyRunner):
    """Get policy object across old/new RSL-RL versions."""
    if hasattr(runner.alg, "policy"):
        return runner.alg.policy
    if hasattr(runner.alg, "actor_critic"):
        return runner.alg.actor_critic
    if hasattr(runner.alg, "get_policy"):
        return runner.alg.get_policy()
    raise AttributeError("Could not find policy on runner.alg")


def _get_obs_normalizer(runner: OnPolicyRunner):
    """Get observation normalizer across old/new RSL-RL versions.

    Newer RSL-RL versions may not expose runner.obs_normalizer.
    In that case, exporting with normalizer=None is valid.
    """
    candidates = [
        runner,
        getattr(runner, "alg", None),
        getattr(getattr(runner, "alg", None), "policy", None),
        getattr(getattr(runner, "alg", None), "actor_critic", None),
    ]

    names = [
        "obs_normalizer",
        "actor_obs_normalizer",
        "student_obs_normalizer",
        "normalizer",
    ]

    for obj in candidates:
        if obj is None:
            continue
        for name in names:
            if hasattr(obj, name):
                normalizer = getattr(obj, name)
                if normalizer is not None:
                    return normalizer

    return None


class MyOnPolicyRunner(OnPolicyRunner):
    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)

        if self.logger_type in ["wandb"]:
            policy_path = path.split("model")[0]
            filename = policy_path.split("/")[-2] + ".onnx"

            policy = _get_policy(self)
            normalizer = _get_obs_normalizer(self)

            export_policy_as_onnx(
                policy,
                normalizer=normalizer,
                path=policy_path,
                filename=filename,
            )
            attach_onnx_metadata(self.env.unwrapped, wandb.run.name, path=policy_path, filename=filename)
            wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))


class MotionOnPolicyRunner(OnPolicyRunner):
    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu", registry_name: str = None
    ):
        super().__init__(env, train_cfg, log_dir, device)
        self.registry_name = registry_name

    def save(self, path: str, infos=None):
        """Save the model and training information."""
        super().save(path, infos)

        if self.logger_type in ["wandb"]:
            policy_path = path.split("model")[0]
            filename = policy_path.split("/")[-2] + ".onnx"

            policy = _get_policy(self)
            normalizer = _get_obs_normalizer(self)

            export_motion_policy_as_onnx(
                self.env.unwrapped,
                policy,
                normalizer=normalizer,
                path=policy_path,
                filename=filename,
            )
            attach_onnx_metadata(self.env.unwrapped, wandb.run.name, path=policy_path, filename=filename)
            wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))

            # link the artifact registry to this run
            if self.registry_name is not None:
                wandb.run.use_artifact(self.registry_name)
                self.registry_name = None