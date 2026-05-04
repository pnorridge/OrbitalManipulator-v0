import numpy as np

from dataclasses import dataclass, field
import hydra
from hydra.core.config_store import ConfigStore


import gymnasium as gym
import Envs  # This triggers the registration in Envs/__init__.py

from Envs.env_configs import SpaceEnvConfig


cs = ConfigStore.instance()
cs.store(name="base_config", node=SpaceEnvConfig)

@hydra.main(config_path=".", config_name="config", version_base="1.3")
def main(cfg: SpaceEnvConfig):

    cfg.simulation.render_mode = 'off' # you really don't want to be rendering them all!
    
    # Create 4 instances running in parallel
    # Note: "async" (default) uses multiprocessing, "sync" runs them sequentially.
    envs = gym.make_vec("OribitalManipulator-Simple-v0", num_envs=4, vectorization_mode="async", cfg = cfg)
   
    # Reset the environments and get the initial observations
    observations, infos = envs.reset(seed=42)

    # Check the number of environments
    print("Number of environments:", envs.num_envs)
    print("Observation space:", envs.observation_space)

    for step in range(500): 

        # Sample a random action for each environment in the batch

        actions = envs.action_space.sample() 

        # Step the environments
        observations, rewards, terminations, truncations, infos = envs.step(actions)

        print("Rewards:", rewards) # Output will be (4,)

    # Close the environments when done
    envs.close()

if __name__ == "__main__":
    main()