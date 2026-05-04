from dataclasses import dataclass, field
from omegaconf import MISSING
from hydra.core.config_store import ConfigStore
import hydra


# Reward Design
@dataclass
class RewardConfig:
  type: str = "dense" # choices: [dense, sparse]
  use_pos_err_penalty: bool = True
  pos_err_thres: float = 0.1
  use_ori_err_penalty: bool = True
  ori_err_thres: float = 0.3
  use_ori_decrease_reward: bool = True
  use_smooth_penalty: bool = True
  use_done_reward: bool = False
  use_collision_penalty: bool = False
  use_rw_speed_limit: bool = True
  k_pos: float  = 0.5
  k_ori_p: float  = 0.125
  k_ori_r: float  = 0.15
  k_smooth: float  = 0.15
  k_done: float  = 0.1
  k_rw_speed: float  = 0.1



# Environment & Simulation
@dataclass
class SimulationConfig:
    time_interval: float = 100.0
    max_episode_steps: int = 500
    render_mode: str | None = None
    joint_max_vel: float = 3.0
    fps_check_times: int = 300
    pos_zero_origin: str = "ee" # choices: [ee, ab]
    obs_type: str = "eterrcprdpopv"
    target_r_max: float  = 1.0
    target_r_min: float  = 0.5

@dataclass
class SpaceEnvConfig:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

