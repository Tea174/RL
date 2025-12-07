from stable_baselines3 import PPO, DQN, A2C, SAC
import gymnasium as gym
from utils import load_config
from stable_baselines3.common.callbacks import CheckpointCallback
import os
from pathlib import Path


def train_baseline(cfg_path=None):
    # Get the project root directory (Student folder)
    script_dir = Path(__file__).resolve().parent  # src/
    project_root = script_dir.parent  # Student/

    if cfg_path is None:
        cfg_path = project_root / "config" / "config_baseline.yaml"

    cfg = load_config(str(cfg_path))

    # Create directories relative to project root
    results_dir = project_root / "results" / "baseline"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Algorithm mapping
    algo_map = {
        "PPO": PPO,
        "DQN": DQN,
        "A2C": A2C,
        "SAC": SAC
    }

    algo_class = algo_map[cfg['algorithm']]

    # Run multiple trials
    for trial in range(cfg['num_trials']):
        print(f"\n{'=' * 50}")
        print(f"Starting Trial {trial + 1}/{cfg['num_trials']}")
        print(f"{'=' * 50}\n")

        # Create environment
        env = gym.make(cfg['environment'])

        # Create log directories
        log_dir = project_root / "logs" / "baseline" / f"{cfg['algorithm']}_trial{trial}"
        checkpoint_dir = log_dir / "checkpoints"
        log_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Initialize model
        model = algo_class(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=str(log_dir)
        )

        # Setup checkpoint callback
        cb = CheckpointCallback(
            save_freq=cfg["checkpoint_freq"],
            save_path=str(checkpoint_dir),
            name_prefix="model"
        )

        # Train the model
        print(f"Training {cfg['algorithm']} on {cfg['environment']}...")
        model.learn(total_timesteps=cfg["timesteps"], callback=cb)

        # Save final model
        model.save(str(results_dir / f"{cfg['algorithm']}_trial{trial}"))
        print(f"Trial {trial + 1} completed and saved!")

        # Close environment
        env.close()

    print(f"\n{'=' * 50}")
    print(f"All {cfg['num_trials']} trials completed!")
    print(f"{'=' * 50}\n")


if __name__ == '__main__':
    train_baseline()