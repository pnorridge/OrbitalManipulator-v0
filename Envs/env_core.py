import pybullet as p
import numpy as np

from .env_configs import RewardConfig

# Base class for actuators

class Actuator:
    def apply(self, body_id, command):
        raise NotImplementedError

# Reaction Wheel model (one wheel)

class ReactionWheel(Actuator):

    def __init__(self, axis=[0, 0, 1], max_torque=50.0, max_rpm=5000):
        self.axis = np.array(axis)
        self.max_torque = max_torque
        self.max_rpm = max_rpm
        self.current_rpm = 0.0 

    def apply(self, body_id, command, dt=0.05):
        # If we are already spinning at max speed, we can't accelerate anymore
        if abs(self.current_rpm) >= self.max_rpm and (command * self.current_rpm > 0):
            command = 0.0 
            
        torque = self.axis * np.clip(command, -1, 1) * self.max_torque
        
        # Update internal state based on the torque we just applied

        wheel_inertia = 0.01 
        self.current_rpm += (np.linalg.norm(torque) / wheel_inertia) * dt * np.sign(command)
        
        p.applyExternalTorque(
            objectUniqueId=body_id,
            linkIndex=-1,
            torqueObj=torque.tolist(),
            flags=p.WORLD_FRAME
        )


# Spacecraft model

class Spacecraft:
    def __init__(self, start_pos, start_quat, urdf_path, actuators=None):
        self.start_pos = start_pos
        self.start_quat = start_quat
        self.actuators = actuators if actuators else {}
        self.target_pos = np.zeros(3)
        self.target_quat = np.array([0, 0, 0, 1])
        
  

        self.body_id = p.loadURDF(
            urdf_path, 
            self.start_pos, 
            self.start_quat, 
            useFixedBase=False,
            flags=p.URDF_USE_INERTIA_FROM_FILE| 
                  p.URDF_USE_SELF_COLLISION | 
                  p.URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS
        )
        p.changeDynamics(self.body_id, -1, linearDamping=0, angularDamping=0)

        self.num_joints = p.getNumJoints(self.body_id)
        self.arm_joints = [j for j in range(self.num_joints) if p.getJointInfo(self.body_id, j)[2] != p.JOINT_FIXED]
        
        # Determine the End Effector index (usually the last joint/link)
        self.ee_index = self.arm_joints[-1] if self.arm_joints else -1

        # Add this after self.agent = SpacecraftAgent(...)
        dynamics_info = p.getDynamicsInfo(self.body_id, -1)



    def set_target(self, pos, quat):
        self.target_pos = pos
        self.target_quat = quat

    def reset(self, start_quat = None):
        if not start_quat is None:
            self.start_quat = start_quat
        p.resetBasePositionAndOrientation(self.body_id, self.start_pos, self.start_quat)
        for j in self.arm_joints:
            p.resetJointState(self.body_id, j, targetValue=0, targetVelocity=0)

    def apply_action(self, arm_velocities, actuator_commands=None):
        p.setJointMotorControlArray(
            bodyUniqueId=self.body_id,
            jointIndices=self.arm_joints,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocities=arm_velocities,
            forces=[150] * len(self.arm_joints)
        )
        
        if actuator_commands:
            for name, cmd in actuator_commands.items():
                if name in self.actuators:
                    self.actuators[name].apply(self.body_id, cmd)

    def get_state(self):
        base_pos, base_quat = p.getBasePositionAndOrientation(self.body_id)
        joint_states = p.getJointStates(self.body_id, self.arm_joints)
        joint_pos = [state[0] for state in joint_states]
        joint_vel = [state[1] for state in joint_states]
        
        # Get End Effector state
        ee_state = p.getLinkState(self.body_id, self.ee_index)
        ee_pos = ee_state[4]  # worldLinkFramePosition
        ee_quat = ee_state[5] # worldLinkFrameOrientation
        
        # Get base velocity
        base_lin_vel, base_ang_vel = p.getBaseVelocity(self.body_id)

        if self.actuators:
            state =        {
            "base_pos": np.array(base_pos),
            "base_quat": np.array(base_quat),
            "base_lin_vel": np.array(base_lin_vel), 
            "base_ang_vel": np.array(base_ang_vel),  
            "joint_pos": np.array(joint_pos),
            "joint_vel": np.array(joint_vel),
            "ee_pos": np.array(ee_pos),
            "ee_quat": np.array(ee_quat),
            "target_pos": np.array(self.target_pos),
            "target_quat": np.array(self.target_quat),
            "actuator_state": np.array([a.current_rpm for a in self.actuators.values()])
        } 

        else:
            state =  {
            "base_pos": np.array(base_pos),
            "base_quat": np.array(base_quat),
            "base_lin_vel": np.array(base_lin_vel), 
            "base_ang_vel": np.array(base_ang_vel),  
            "joint_pos": np.array(joint_pos),
            "joint_vel": np.array(joint_vel),
            "ee_pos": np.array(ee_pos),
            "ee_quat": np.array(ee_quat),
            "target_pos": np.array(self.target_pos),
            "target_quat": np.array(self.target_quat),
        }

        return state
    


    
# Reward calculation 
class RewardCalculator:
    def __init__(self, cfg: RewardConfig):
        self.config = cfg

    def compute_reward(self, achieved_goal, desired_goal, info):
        """
        The SB3-compatible HER reward function. Fully vectorized.
        Extracts penalties from the 'info' dict to include them in the HER updates
        (retaining the original paper's setup).
        """
        # 1. Ensure 2D arrays for vectorized batch math
        if len(achieved_goal.shape) == 1:
            achieved_goal = achieved_goal.reshape(1, -1)
            desired_goal = desired_goal.reshape(1, -1)

        # 2. Extract Pos (first 3) and Quat (last 4) from the 7D goal arrays
        achieved_pos = achieved_goal[:, :3]
        achieved_quat = achieved_goal[:, 3:]
        desired_pos = desired_goal[:, :3]
        desired_quat = desired_goal[:, 3:]

        # 3. Calculate Distances
        dis_pos = np.linalg.norm(achieved_pos - desired_pos, axis=-1)
        
        # Quaternion distance: 2 * arccos(|q1 dot q2|)
        dot_product = np.sum(achieved_quat * desired_quat, axis=-1)
        dot_product = np.clip(dot_product, -1.0, 1.0)
        dis_ori = 2.0 * np.arccos(np.abs(dot_product))

        # 4. Initialize reward array
        rewards = np.zeros_like(dis_pos)

        # 5. Goal-Dependent Rewards
        if self.config.use_pos_err_penalty:
            rewards -= dis_pos * self.config.k_pos
        if self.config.use_ori_err_penalty:
            rewards -= dis_ori * self.config.k_ori_p

        # Completion rewards
        if self.config.use_done_reward:
            pos_success = dis_pos < self.config.pos_err_thres
            ori_success = dis_ori < self.config.ori_err_thres
            
            done_reward_pos = (self.config.pos_err_thres - dis_pos) * pos_success / self.config.pos_err_thres
            done_reward_ori = (self.config.ori_err_thres + dis_ori) * ori_success / self.config.ori_err_thres
            rewards += (done_reward_pos + done_reward_ori) * self.config.k_done


        # Add action_penalties if they are in the info
        if isinstance(info, list):
            penalties = np.array([i.get('action_penalties', 0.0) for i in info])
        else:
            penalties = info.get('action_penalties', 0.0)
        rewards += penalties

        # Add ori_decrease_reward if the appropriate data is in the info
        if self.config.use_ori_decrease_reward:
            # Extract the last achieved quat from the info dict
            if isinstance(info, list):
                last_quats = np.array([i.get('last_achieved_quat', achieved_quat[idx]) for idx, i in enumerate(info)])
            else:
                last_quats = info.get('last_achieved_quat', achieved_quat)

            # Calculate distance from LAST state to the NEW goal
            last_dot = np.sum(last_quats * desired_quat, axis=-1)
            last_dot = np.clip(last_dot, -1.0, 1.0)
            last_dis_ori = 2.0 * np.arccos(np.abs(last_dot))
            
            # Calculate progress and add it to the rewards
            ori_progress = (last_dis_ori - dis_ori) * self.config.k_ori_r
            rewards += ori_progress

        # Sparse override
        done = (dis_pos < self.config.pos_err_thres) & (dis_ori < self.config.ori_err_thres)
        if self.config.type == 'sparse':
            rewards = done.astype(np.float32)

        # Return scalar if single-step, array if batched
        rewards = rewards[0] if len(rewards) == 1 else rewards

        info = {'dis_pos': dis_pos, 'dis_ori': dis_ori, 'is_success': done} | info
    
        return rewards, done, info
    

    def compute_action_penalties(self, current_state, action):
        """
        Calculates all penalties that do NOT depend on the target goal.
        This runs once per environment step.
        """
        penalty = 0.0

        # SMOOTHNESS
        if self.config.use_smooth_penalty:
            target_current_delta_np = np.sum(
                np.max([np.abs(action['arm'] - current_state['joint_vel']) - 0.5,
                        np.zeros_like(current_state['joint_vel'])],
                    axis=0
                ),
                axis=0
            )
            penalty -= self.config.k_smooth * target_current_delta_np

        # COLLISION
        if self.config.use_collision_penalty:
            clearance = action.get('clearance', 10.0)
            if clearance < 0.05:
                penalty -= 50.0

        # RW SPEED LIMIT
        if self.config.use_rw_speed_limit:
            rw = current_state['actuator_state']
            speed_sq = -(rw[0]**2 + rw[1]**2 + rw[2]**2)/1e7
            penalty += speed_sq * self.config.k_rw_speed

        return penalty
