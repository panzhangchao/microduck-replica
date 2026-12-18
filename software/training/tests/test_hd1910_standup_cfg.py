"""HD1910 StandUp tasks must use Feetech BAM while preserving StandUp contracts."""

import mujoco
import numpy as np
import pytest
import torch
from bam.model import load_model
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg


BASE = "Mjlab-StandUp-Flat-MicroDuck"
FLAT = f"{BASE}-HD1910"
ROUGH = "Mjlab-StandUp-Rough-MicroDuck-HD1910"
JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]


@pytest.mark.parametrize("task", [FLAT, ROUGH])
def test_hd1910_standup_registered(task):
    assert task in list_tasks()


def test_hd1910_standup_loads_feetech_bam_model():
    actuator = load_env_cfg(FLAT).scene.entities["robot"].articulation.actuators[0]
    model = load_model(actuator.json_path)
    assert type(model.actuator).__name__ == "STS3215Actuator"
    assert actuator.kp_fw == 5.0
    assert actuator.vin_min <= actuator.vin_range[0] <= actuator.vin_range[1]
    assert actuator.delay_min_lag == 3
    assert actuator.delay_max_lag == 6


@pytest.mark.parametrize("task", [FLAT, ROUGH])
@pytest.mark.parametrize("play", [False, True])
def test_hd1910_standup_preserves_geometry_curriculum_and_policy_contract(task, play):
    cfg = load_env_cfg(task, play=play)
    base = load_env_cfg(task.removesuffix("-HD1910"), play=play)
    robot = cfg.scene.entities["robot"]
    original = base.scene.entities["robot"]
    model = robot.spec_fn().compile()
    base_model = original.spec_fn().compile()
    joint_names = [
        model.joint(i).name
        for i in range(model.njnt)
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
        and not model.joint(i).name.startswith("passive_")
    ]
    assert joint_names == JOINTS
    assert model.nu == 14
    np.testing.assert_array_equal(model.body_mass, base_model.body_mass)
    np.testing.assert_array_equal(model.body_inertia, base_model.body_inertia)
    assert robot.init_state == original.init_state
    assert list(cfg.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert cfg.actions == base.actions
    assert cfg.decimation * cfg.sim.mujoco.timestep == pytest.approx(0.02)
    assert "expand_bam_friction_fields" in cfg.events
    assert "set_ground_state" in cfg.events
    if not play:
        assert "ground_state_mix" in cfg.curriculum


def test_hd1910_standup_factory_does_not_mutate_base_task():
    from mjlab_microduck.tasks.microduck_hd1910_env_cfg import (
        make_microduck_hd1910_standup_env_cfg,
    )
    from mjlab_microduck.tasks.microduck_standup_env_cfg import (
        make_microduck_standup_env_cfg,
    )

    first = make_microduck_hd1910_standup_env_cfg()
    first_robot = first.scene.entities["robot"]
    first_robot.articulation.actuators[0].kp_fw = 99
    first_robot.init_state.joint_pos[".*left_hip_pitch.*"] = 1.0
    second = make_microduck_hd1910_standup_env_cfg()
    original = make_microduck_standup_env_cfg()
    assert second.scene.entities["robot"].articulation.actuators[0].kp_fw == 5.0
    assert second.scene.entities["robot"].init_state == original.scene.entities["robot"].init_state
    original_actuator = original.scene.entities["robot"].articulation.actuators[0]
    assert original_actuator.motor_name == "xl330"
    assert original_actuator.kp_fw == 200.0
    rl_cfg = load_rl_cfg(FLAT)
    assert rl_cfg.experiment_name == "microduck_hd1910_standup"
    assert rl_cfg.logger == "tensorboard"
    assert rl_cfg.actor.obs_normalization


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo Warp needs CUDA")
def test_hd1910_standup_rollout_finite_across_ground_poses():
    cfg = load_env_cfg(FLAT)
    cfg.scene.num_envs = 8
    cfg.events["set_ground_state"].params.update(
        {
            "standing_prob": 0.25,
            "sitting_prob": 0.25,
            "face_down_prob": 0.25,
            "face_up_prob": 0.25,
        }
    )
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        obs, _ = env.reset(seed=7)
        assert obs["actor"].shape == (8, 61)
        assert env.action_manager.total_action_dim == 14
        for step in range(20):
            action = torch.zeros((8, 14), device=env.device)
            obs, reward, _, _, _ = env.step(action)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(reward).all()
            assert torch.isfinite(env.scene["robot"].data.joint_pos).all()
            if step == 9:
                env.reset(env_ids=torch.tensor([0, 3], device=env.device))
    finally:
        env.close()
