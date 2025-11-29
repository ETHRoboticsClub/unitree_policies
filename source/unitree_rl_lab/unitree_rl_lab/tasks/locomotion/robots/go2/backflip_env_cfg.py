import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.assets.robots.unitree import UNITREE_GO2_CFG as ROBOT_CFG
from unitree_rl_lab.tasks.locomotion import mdp

# --- simple flat terrain
COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
    },
)


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Scene with Unitree Go2 on flat pad."""

    # ground
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=COBBLESTONE_ROAD_CFG,
        max_init_terrain_level=1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAAC_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    # robot
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=6, track_air_time=True
    )

    # light
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class EventCfg:
    """Domain randomization & resets."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 1.2),
            "dynamic_friction_range": (0.8, 1.2),
            "restitution_range": (0.0, 0.05),
            "num_buckets": 32,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-0.2, 0.2),
            "operation": "add",
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-0.1, 0.1)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (-0.5, 0.5)},
    )

    # interval pushes
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(6.0, 12.0),
        params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
    )


@configclass
class CommandsCfg:
    """Define a dummy velocity command so reward terms that require a command_name do not crash."""

    # Use the same type as velocity env, but ranges ~0 ⇒ command ~0
    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(9999.0, 9999.0),
        rel_standing_envs=1.0,
        debug_vis=False,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        ),
    )


@configclass
class ActionsCfg:
    """Action specs."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.8,
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
    )


@configclass
class ObservationsCfg:
    """Observations."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.3,
            clip=(-100, 100),
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            clip=(-100, 100),
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            clip=(-100, 100),
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.05,
            clip=(-100, 100),
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        # --- FIX 1: Add time_phase observation ---
        time_phase = ObsTerm(func=mdp.episode_time_phase, clip=(-1, 1))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100, 100))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.3, clip=(-100, 100))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100))
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))

    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Rewards for jump → rotate → land backflip."""

    # Use single-flip version: stops rewarding after first flip is complete
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_single_flip,
        weight=1.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )

    air_time_variance = RewTerm(
        func=mdp.air_time_variance_penalty,
        weight=-0.4,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
    )

    # Use single-flip version: stops rewarding after first flip is complete
    upward_vel_air = RewTerm(
        func=mdp.upward_vel_air_single_flip,
        weight=0.05,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # discourage yaw spin only in air
    non_yaw_spin_air = RewTerm(
        func=mdp.yaw_rate_penalty_air,
        weight=-0.30,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # discourage rotation about wrong axis (roll) while airborne
    non_target_leak = RewTerm(
        func=mdp.non_target_axis_leak_air,
        weight=-0.60,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "target_axis": "pitch",
        },
    )

    # Encourage pitch rotation speed in air - stops after first flip
    pitch_rate_air = RewTerm(
        func=mdp.pitch_rate_air_single_flip,
        weight=0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "axis": "pitch",
        },
    )

    backflip_progress = RewTerm(
        func=mdp.backflip_progress,
        weight=14.0,  # dominate jump-only local optimum
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "axis": "pitch",
            "full_rotation_rad": math.pi,
            "upright_bonus": 0.0,
            "air_only": True,
            "landing_window_s": 0.6,
            "min_airtime_for_progress": 0.1,
            "single_flip_only": True,  # Stop rewarding after first flip!
        },
    )

    land_on_feet = RewTerm(
        func=mdp.post_flip_land_reward,
        weight=2.0,  # A good positive bonus for landing
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "min_airtime_s": 0.1,  # a short jump counts
        },
    )

    # ========================
    # POST-LANDING STABILIZATION
    # ========================
    # Reward staying upright after landing - BIG reward for stable standing
    post_land_upright = RewTerm(
        func=mdp.post_land_upright,
        weight=8.0,  # Increased from 3.0 - make standing very rewarding
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "min_airtime_s": 0.1,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Penalize horizontal drift after landing
    post_land_base_vel = RewTerm(
        func=mdp.post_land_base_velocity_penalty,
        weight=-3.0,  # Increased from -1.5
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "min_airtime_s": 0.1,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Penalize wobbling/angular velocity after landing
    post_land_ang_vel = RewTerm(
        func=mdp.post_land_ang_velocity_penalty,
        weight=-2.0,  # Increased from -0.8
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "min_airtime_s": 0.1,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Encourage returning to default stance after landing
    post_land_stance = RewTerm(
        func=mdp.post_land_default_stance,
        weight=-1.0,  # Increased from -0.5
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "min_airtime_s": 0.1,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Penalize attempting a second flip - MASSIVE penalty
    second_flip_penalty = RewTerm(
        func=mdp.penalize_second_flip,
        weight=-50.0,  # Increased from -20.0 - very strong penalty
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "axis": "pitch",
            "min_airtime_s": 0.15,
        },
    )

    # regularizers
    base_linear_velocity = RewTerm(
        func=mdp.lin_vel_z_l2, weight=-0.5
    )  # Enable base velocity penalty
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.0008)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.0e-7)
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1.5e-4)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.06)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-6.0)
    energy = RewTerm(func=mdp.energy, weight=-1.5e-5)
    flat_orientation_l2 = RewTerm(
        func=mdp.flat_orientation_l2, weight=-0.8
    )  # Enable orientation penalty

    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.06,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,  # Enable penalty for body contacts (curriculum will ramp this up)
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["base", "Head_.*", ".*_hip", ".*_thigh", ".*_calf"],
            ),
        },
    )


@configclass
class TerminationsCfg:
    """Done terms for acrobatics."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    base_height = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": 0.05}
    )

    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.7},  # Tighter: ~40 deg (was 1.0 ~57deg)
    )

    successful_backflip = DoneTerm(
        func=mdp.successful_backflip,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "upright_tol_rad": 0.25,  # Tighter tolerance: ~14 degrees (was 0.35 ~20deg)
            "axis": "pitch",
            "min_airtime_s": 0.15,
            "post_land_stable_s": 0.1,  # Terminate quickly after landing (was 0.5s)
            "full_rotation_rad": 2.0 * math.pi,
        },
    )


@configclass
class CurriculumCfg:
    """Gradually increase difficulty."""

    undesired_contacts_penalty = CurrTerm(
        func=mdp.progressive_penalty_weight,
        params={
            "term_name": "undesired_contacts",
            "start_weight": -1.0,  # Start with moderate penalty
            "end_weight": -4.0,  # Ramp up to strong penalty
            "num_steps": 1_000_000,  # Over 1M steps
        },
    )


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Backflip environment for Unitree Go2 (RL)."""

    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()  # <-- IMPORTANT: register dummy command

    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 3.0  # Shorter episode - only time for one flip

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = False


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    """Small play config for visualization."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 1
        self.scene.terrain.terrain_generator.num_cols = 1
