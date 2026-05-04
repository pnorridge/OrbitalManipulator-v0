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
    env = gym.make("OribitalManipulator-Simple-v0", cfg=cfg)

    print("Collecting test episodes...")
    


    obs, info = env.reset()
    total_reward = 0
    
    # --- HER DEMO: List to store transitions for the first run ---
    episode_memory = []

    for step in range(500):
        # Generate a random action
        action = env.action_space.sample()
        
        # Step the environment
        next_obs, reward, terminated, truncated, info = env.step(action)
        
        # --- HER DEMO: Save the transition memory ---

        episode_memory.append({
            'achieved_goal': next_obs['achieved_goal'],
            'original_reward': reward,
            'info': info
        })
    
        total_reward += reward
        obs = next_obs

        if terminated or truncated:
            break 

    print(f"Episode finished. Steps {step+1}. Total reward {total_reward:.2f} ")

    # ==========================================
    # === HINDSIGHT EXPERIENCE REPLAY DEMO ===
    # ==========================================

    print("\n" + "="*50)
    print("🚀 RUNNING MANUAL HER ON EPISODE 0 🚀")
    print("="*50)
    
    # 1. The 'Future' Strategy: Pick the final state the robot reached
    final_transition = episode_memory[-1]
    hallucinated_goal = final_transition['achieved_goal']
    
    original_target_pos = obs['desired_goal'][:3]
    hallucinated_target_pos = hallucinated_goal[:3]
    
    print(f"Original Goal (Target Pos)   : {original_target_pos}")
    print(f"Hallucinated Goal (Final Pos): {hallucinated_target_pos}\n")
    
    # 2. Replay the episode in hindsight
    print("Recomputing Rewards with Hallucinated Goal...")
    print(f"{'Step':<6} | {'Original Reward':<20} | {'HER Reward':<20}")
    print("-" * 50)
    
    for t, transition in enumerate(episode_memory):

        # We pass the state the robot actually reached at step T
        step_achieved_goal = transition['achieved_goal']
        # step_info includes the action penalties and the last state orientation (needed for the use_ori_decrease_reward)  
        step_info = transition['info']
          
        # 3. Call the compute_reward function using the NEW goal
        # Note: We use env.unwrapped to bypass Gym wrappers
        her_reward = env.unwrapped.compute_reward(
            achieved_goal=step_achieved_goal, 
            desired_goal=hallucinated_goal, 
            info=step_info
        )

        # Print a sample of steps (First 5, Last 5, and intervals of 100)
        if t < 5 or t > len(episode_memory) - 6 or t % 100 == 0:
            print(f"{t:<6} | {transition['original_reward']:<20.4f} | {float(her_reward):<20.4f}")
        elif t == 5:
            print(f"...    | ...                  | ...")
    
    print("="*50 + "\n")

    env.close()

if __name__ == "__main__":
    main()