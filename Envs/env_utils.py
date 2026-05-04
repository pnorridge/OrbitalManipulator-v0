import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation as R


def quat_to_cont_repre(quat):
    """
    Converts a quaternion to a 6D continuous rotation representation.
    This extracts the first two columns of the 3x3 rotation matrix.
    """
    # R.from_quat expects [x, y, z, w]
    mat = R.from_quat(quat).as_matrix()
    # Flatten the first two columns
    return np.concatenate([mat[:, 0], mat[:, 1]])



def state_to_obs(state_dict, state_dim_choose='eterr3p4qdpopv'):
    """
    Converts raw environment state to an observation vector based on the specified state dimension choice.
    
    Options for state_dim_choose:
    - 'eterr3p4qdpopv': Uses Quaternions (4D) for orientation.
    - 'eterr3p3edpopv': Uses Euler angles (3D) for orientation.
    - 'eterrcprdpopv': Uses Continuous Representation (6D) for orientation.
    """

    # 1. Transform EVERYTHING to the Egocentric Base Frame
    inv_base_pos, inv_base_quat = p.invertTransform(state_dict['base_pos'], state_dict['base_quat'])
    
    local_target_pos, local_target_quat = p.multiplyTransforms(
        inv_base_pos, inv_base_quat, state_dict['target_pos'], state_dict['target_quat']
    )
    local_ee_pos, local_ee_quat = p.multiplyTransforms(
        inv_base_pos, inv_base_quat, state_dict['ee_pos'], state_dict['ee_quat']
    )

    # 2. Calculate Position Error and Distance
    err_pos = np.array(local_target_pos) - np.array(local_ee_pos)
    dis_pos = np.array([np.linalg.norm(err_pos)])
    
    # 3. Calculate Orientation Error and Distance
    err_quat = p.getDifferenceQuaternion(local_ee_quat, local_target_quat)
    
    q_w = np.clip(err_quat[3], -1.0, 1.0)
    dis_ori = np.array([2.0 * np.arccos(q_w)])

    # 4. Get Internal Robot State
    joint_pos = np.array(state_dict['joint_pos'])
    joint_vel = np.array(state_dict['joint_vel'])
    
    local_ee_pos = np.array(local_ee_pos)
    local_target_pos = np.array(local_target_pos)

    # 1. Get the rotation only (ignore translation for vectors)
    _, inv_base_quat = p.invertTransform([0, 0, 0], state_dict['base_quat'])

    # 2. Rotate the Linear Velocity into the local frame
    # We treat the velocity as a 'position' for the sake of the transformation
    local_base_lin_vel, _ = p.multiplyTransforms(
        [0, 0, 0], inv_base_quat, state_dict['base_lin_vel'], [0, 0, 0, 1]
    )

    # 3. Rotate the Angular Velocity (Rotation Speed) into the local frame
    # This is the 'omega' you need for your detumble control
    local_base_ang_vel, _ = p.multiplyTransforms(
        [0, 0, 0], inv_base_quat, state_dict['base_ang_vel'], [0, 0, 0, 1]
    )

    # 5. Build the final observation array based on state_dim_choose
    if state_dim_choose == 'eterr3p4qdpopv':
        # state: [End{x,y,z}, Tar{x,y,z}, Err{x,y,z}, End{x,y,z,w}, Tar{x,y,z,w}, Err{x,y,z,w}, Dis_pos, Dis_ori, Joint_Pos[6], Joint_Vel[6]]
        obs_array = np.concatenate([
            local_ee_pos, local_target_pos, err_pos,
            local_ee_quat, local_target_quat, err_quat,
            dis_pos, dis_ori,
            joint_pos, joint_vel,
            local_base_ang_vel
        ]).astype(np.float32)

    elif state_dim_choose == 'eterr3p3edpopv':
        # state: [End{x,y,z}, Tar{x,y,z}, Err{x,y,z}, End{Euler}, Tar{Euler}, Err{Euler}, Dis_pos, Dis_ori, Joint_Pos[6], Joint_Vel[6]]
        local_ee_euler = R.from_quat(local_ee_quat).as_euler('xyz')
        local_target_euler = R.from_quat(local_target_quat).as_euler('xyz')
        err_euler = R.from_quat(err_quat).as_euler('xyz')
        
        obs_array = np.concatenate([
            local_ee_pos, local_target_pos, err_pos,
            local_ee_euler, local_target_euler, err_euler,
            dis_pos, dis_ori,
            joint_pos, joint_vel,
            local_base_ang_vel
        ]).astype(np.float32)

    elif state_dim_choose == 'eterrcprdpopv':
        # state: [End{x,y,z}, Tar{x,y,z}, Err{x,y,z}, End{6D_cont}, Tar{6D_cont}, Err{6D_cont}, Dis_pos, Dis_ori, Joint_Pos[6], Joint_Vel[6]]
        # (Alternatively, you can import quat_to_cont_repre_np from your Utils.utils if it is available in this file's scope)
        local_ee_cr = quat_to_cont_repre(local_ee_quat)
        local_target_cr = quat_to_cont_repre(local_target_quat)
        err_cr = quat_to_cont_repre(err_quat)

        obs_array = np.concatenate([
            local_ee_pos, local_target_pos, err_pos,
            local_ee_cr, local_target_cr, err_cr,
            dis_pos, dis_ori,
            joint_pos, joint_vel,
            local_base_ang_vel
        ]).astype(np.float32)
        
    else:
        raise ValueError(f"Unrecognized state_dim_choose: {state_dim_choose}")

    return obs_array

# Class to generate observations from state
class SpaceObsProcessor:
    def __init__(self, obs = "eterrcprdpopv", with_rws = False):
        self.mode = obs
        self.with_rws = with_rws
        # Map modes to their resulting vector lengths
        if with_rws:
            self.shapes = {
                'eterr3p4qdpopv': 41,
                'eterr3p3edpopv': 38,
                'eterrcprdpopv': 47
            }
        else:
            self.shapes = {
            'eterr3p4qdpopv': 38,
            'eterr3p3edpopv': 35,
            'eterrcprdpopv': 44
            }
    

    @property
    def observation_shape(self):
        return (self.shapes[self.mode],)

    def process(self, state_dict):
        obs = state_to_obs(state_dict, state_dim_choose=self.mode)
        if self.with_rws:
            obs = np.concatenate((obs, state_dict['actuator_state'])).astype(np.float32)
        return obs