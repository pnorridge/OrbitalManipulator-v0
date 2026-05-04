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

    print("Initializing Environment via gym.make...")
    
    env = gym.make("OribitalManipulator-Wheels-v0", cfg = cfg)

    print("Collecting a test episode...")
    
    for run in range(200): 

        obs, info = env.reset()
        total_reward = 0

        for step in range(500):
            # Generate a random action
            action = env.action_space.sample()
            
            # Step the environment
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            # ACCESSING INTERNAL DATA:
            # When using gym.make, the actual class is often wrapped (e.g., TimeLimit).
            # To access 'agent', use the .unwrapped attribute.
            current_state = env.unwrapped.agent.get_state()
            
            total_reward += reward

            if terminated or truncated:
                break 

            

        print(f"Episode finished. Steps {step}. Total reward {reward} ")

    env.close()

if __name__ == "__main__":
    main()