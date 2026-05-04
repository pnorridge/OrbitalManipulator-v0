import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p


from .env_core import Spacecraft, RewardCalculator, ReactionWheel
from .env_utils import SpaceObsProcessor

from .env_configs import SpaceEnvConfig



class OrbitalManipulatorGymEnv(gym.Env): # For full HER compatibility, some libraries prefer gym.GoalEnv
    """OrbitalManipulatorGymEnv class 

    - :meth:`step` - Updates an environment with actions returning the next agent observation, the reward for taking that actions,
      if the environment has terminated or truncated due to the latest action and information from the environment about the step, i.e. metrics, debug info.
    - :meth:`reset` - Resets the environment to an initial state, required before calling step.
      Returns the first agent observation for an episode and information, i.e. metrics, debug info.
    - :meth:`close` - Closes the environment


    - :attr:`action_space` - The Space object corresponding to valid actions, all valid actions should be contained within the space.
    - :attr:`observation_space` - The Space object corresponding to valid observations, all valid observations should be contained within the space.
    - :attr:`spec` - An environment spec that contains the information used to initialize the environment from :meth:`gymnasium.make`"""


    def __init__(self, cfg: SpaceEnvConfig, with_reaction_wheels = False):
    
        super().__init__()

        self.render_mode = cfg.simulation.render_mode
        self.max_steps = cfg.simulation.max_episode_steps
        self.use_reaction_wheels = with_reaction_wheels
        self.current_step = 0


        # Rendering or not
        if self.render_mode == "human":
            p.connect(p.GUI)
            
        else:
            p.connect(p.DIRECT)

        # Set up the Spacecraft model


        satellite_actuators = {
            "rw_x": ReactionWheel(axis=[1, 0, 0]),
            "rw_y": ReactionWheel(axis=[0, 1, 0]),
            "rw_z": ReactionWheel(axis=[0, 0, 1]),
        }

        start_orientation = np.random.uniform(-1,1,3) if self.use_reaction_wheels else [0, 0, 0]

        self.agent = Spacecraft(
            start_pos=[0, 0, 0],
            start_quat=p.getQuaternionFromEuler(start_orientation),
            urdf_path='urdf/unified_satellite_ur5.urdf',
            actuators=satellite_actuators
        )
        
        # Configure action space based which actuators are in use

        action_space = 9 if self.use_reaction_wheels else 6

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(action_space,), dtype=np.float32)

        # Configure the reward function

        self.reward_calc = RewardCalculator(cfg.reward)
        self.last_state = None

        # Define function to convert spacecraft state into an observation
        self.obs_processor = SpaceObsProcessor(cfg.simulation.obs_type, self.use_reaction_wheels) 

        # Define observation space 
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(low=-np.inf, high=np.inf, shape=self.obs_processor.observation_shape, dtype=np.float32),
            "achieved_goal": spaces.Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32),
            "desired_goal": spaces.Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32)
        })


        # Load the visual target (Make sure it's fixed so gravity doesn't drop it)
        self.target_body_id = p.loadURDF(
            'urdf/mug.urdf', 
            basePosition=[0, 0, 0], 
            useFixedBase=True
        )
        
        # Turn off collisions! This makes it a "Ghost" object.
        # It exists visually, but the physics solver ignores it.
        p.setCollisionFilterGroupMask(
            bodyUniqueId=self.target_body_id, 
            linkIndexA=-1, 
            collisionFilterGroup=0, 
            collisionFilterMask=0
        )

        # pybullet configurations

        p.setPhysicsEngineParameter(
            numSolverIterations=100, 
            numSubSteps=2,
            enableConeFriction=0 # Turn off friction calculations we don't need in space
        )
    
        p.setGravity(0, 0, 0)

        p.setTimeStep(1.0 / 1000.0)

        self.dt = 0.05  # 50 milliseconds (20Hz)
    
        p.setTimeStep(self.dt)

    def _get_obs(self):
        """Returns the dictionary observation required by the GoalEnv interface."""
        state = self.agent.get_state()
        
        # The 'observation' is the pre-engineered feature vector from your utils
        flat_obs = self.obs_processor.process(self.agent.get_state())
        
        # 'achieved_goal' is where the end-effector is right now - used for HER
        achieved_goal = np.concatenate([state['ee_pos'], state['ee_quat']]).astype(np.float32)
        
        # 'desired_goal' is where we want to be
        desired_goal = np.concatenate([state['target_pos'], state['target_quat']]).astype(np.float32)

        return {
            "observation": flat_obs,
            "achieved_goal": achieved_goal,
            "desired_goal": desired_goal
        }

    def _get_clearance(self):
        """Helper to check distance between base and EE."""
        closest_points = p.getClosestPoints(
            bodyA=self.agent.body_id, bodyB=self.agent.body_id, 
            distance=10.0, linkIndexA=-1, linkIndexB=self.agent.ee_index
        )
        return closest_points[0][8] if closest_points else 10.0

    # Reset the environment 
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        if self.use_reaction_wheels: 
            new_orient = p.getQuaternionFromEuler(np.random.uniform(-1,1,3))
            self.agent.reset(new_orient)
        else:
            self.agent.reset()
        
        # Randomize Target
        new_target_pos = np.random.uniform(low=[-0.5, -0.5, 0.75], high=[0.5, 0.5, 1.25])
        raw_quat = np.random.standard_normal(4)
        new_target_quat = raw_quat / np.linalg.norm(raw_quat)
        self.agent.set_target(new_target_pos, new_target_quat)
        

        p.resetBasePositionAndOrientation(self.target_body_id, new_target_pos, new_target_quat)

        self.last_state = self.agent.get_state()
        return self._get_obs(), {}

    # Take a single step in the simulation
    def step(self, action):
        self.current_step += 1

        # Apply actions
        arm_cmds = action[0:6]
        if self.use_reaction_wheels:
            actuator_cmds = {"rw_x": action[6], "rw_y": action[7], "rw_z": action[8]}
        else:
            actuator_cmds = {}
        self.agent.apply_action(arm_cmds, actuator_cmds)
        p.stepSimulation()

        # Get updated state and obs
        obs = self._get_obs()
        current_state = self.agent.get_state()

        # Calculate reward
        # This is partitioned compared to the original paper so that we have a cut down 
        # compute_reward for HER and to fit Stable Baselines
        achieved_goal = np.concatenate([current_state['ee_pos'], current_state['ee_quat']])
        desired_goal = np.concatenate([current_state['target_pos'], current_state['target_quat']])

        penalties = self.reward_calc.compute_action_penalties(
            current_state=current_state, 
            action={'arm': arm_cmds, 'clearance': self._get_clearance()}
            ) 

        # Save the info that will be needed for the full reward now and for HER replay 
        info = {'action_penalties': penalties, 
                'last_achieved_quat': self.last_state['ee_quat'] if self.last_state else current_state['ee_quat']}

        # Calculate the core reward and pass in the info that will allow the auxilliary rewards to be added
        reward, terminated, info = self.reward_calc.compute_reward(achieved_goal, desired_goal, info = info)

        truncated = self.current_step >= self.max_steps
        terminated = bool(terminated[0]) if isinstance(terminated, np.ndarray) else bool(terminated)

        self.last_state = current_state
        
        return obs, reward, terminated, truncated, info

    # compute_reward as expected by Stable Baselines
    def compute_reward(self, achieved_goal, desired_goal, info):
        reward, _, _ = self.reward_calc.compute_reward(achieved_goal, desired_goal, info)
        return reward



