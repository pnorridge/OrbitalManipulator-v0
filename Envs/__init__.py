from gymnasium.envs.registration import register

register(
    id="OribitalManipulator-Simple-v0",
    entry_point="Envs.env_space_manipulator:OrbitalManipulatorGymEnv",
    kwargs={"with_reaction_wheels": False}
)

# Reaction wheels version
register(
    id="OribitalManipulator-Wheels-v0",
    entry_point="Envs.env_space_manipulator:OrbitalManipulatorGymEnv",
    kwargs={"with_reaction_wheels": True}
)