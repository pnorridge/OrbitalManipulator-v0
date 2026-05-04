# OrbitalManipulator

Gym enviromnments (OribitalManipulator-Simple-v0, OribitalManipulator-Wheels-v0) based on 

"RTPC: Deep Reinforcement Learning-based Trajectory Planning with Continuous Pose Representation for 6-DoF Free-floating Space Robot"

https://github.com/HIT-YuhuiHu/RTPC 

https://www.sciencedirect.com/science/article/abs/pii/S127096382500611X

The goal is for the arm to reach the mug with the correct orientation to grab it. Observation space is based on end effector position, target position and joint info. Actions are arm and (optionally) reaction wheel velocities

OribitalManipulator-Simple-v0: Arm only
OribitalManipulator-Wheels-v0: Arm + Reaction Wheels (Satellite starts in a random orientation)


Key points for this adaptation:
* Updates to the pybullet configuration to try to improve the physics
* Targets a ghost rather than a physical object in the physics engine
* A number of the options have been removed to keep the environment simple
* Parallelisation of environments is now expected to covered by gymnasium rather than being built in
* Addition of reaction wheels as an alternative environment
* The reward function has been broken up. This is primarily to give the compute_reward function that StableBaselines3 expects for HER, but can be a better option for the loss applied in HER generally.

The original paper has three versions of the loss related to pose. These can be selected with the obs_type parameters. Original naming convntion is retained (in brackets)
* Euler Angles ('eterr3p4qdpopv') Intuitive but suffer from discontinuities and non-uniqueness
* Quaternions ('eterr3p3edpopv'): More efficient than Euler angles but still inherently discontinuous, leading to approximation errors  
* Continuous Pose Representation ('eterrcprdpopv'): 9D tuple derived from the transformation matrix that ensures both uniqueness and continuity, significantly reducing orientation errors

If reaction wheels are selected (use_reaction_wheels = True) the spacecraft starts in an arbitrary orientation for each episode. Otherwise it is in a fixed orientation with the target in reach.

Reaction Wheel option comes with no guarantee! It has not been tried in training.

## Examples

Some test scripts are given with simple examples to try to make it easy to get started. 

* test_script.py - basic example of OribitalManipulator-Simple-v0
* test_script_with_RWs - basic example of OribitalManipulator-Wheels-v0
* test_script_HER.py - how HER would be used with this
* test_script_parallel.py - how to introduce parallelisation

## Requirement

Tested with 

Python == 3.13.12

PyTorch == 2.7.1

NumPy == 2.3.2

PyBullet == 3.2.5

## Conda installation

Conda is recommended to get a pybullet 

conda create -p ./test_env python anaconda

conda activate test_env 

conda install gymnasium

conda install numpy

conda install conda-forge::pybullet

conda install conda-forge::hydra-core

## Acknowledgements

URDF and mesh files were taken from https://github.com/HIT-YuhuiHu/RTPC

UR5 information originally came from ROS-Industrial

Original pybullet_SpaceManipulatorReacherMultiagent file also credited Andrius Bernatavicius
