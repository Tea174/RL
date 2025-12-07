from custom_env_wrapper import CustomRewardWrapper
from utils import load_config
import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C, SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from pathlib import Path
import os


def train_custom(cfg_path="config/config_custom.yaml"):
    """Train agent with custom reward function"""

    # Get project root directory
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    # Load configuration
    if not Path(cfg_path).is_absolute():
        cfg_path = project_root / cfg_path

    cfg = load_config(str(cfg_path))

    # Create results directory
    results_dir = project_root / "results" / "custom"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Algorithm mapping
    algo_map = {
        "PPO": PPO,
        "DQN": DQN,
        "A2C": A2C,
        "SAC": SAC
    }

    # Get algorithm class
    algo_class = algo_map[cfg['algorithm']]

    print(f"\n{'=' * 60}")
    print(f"Training with CUSTOM REWARD")
    print(f"Environment: {cfg['environment']}")
    print(f"Algorithm: {cfg['algorithm']}")
    print(f"Total timesteps: {cfg['timesteps']}")
    print(f"Number of trials: {cfg['num_trials']}")
    print(f"{'=' * 60}\n")

    # Run multiple trials
    for trial in range(cfg['num_trials']):
        print(f"\n{'=' * 50}")
        print(f"Starting Custom Reward Trial {trial + 1}/{cfg['num_trials']}")
        print(f"{'=' * 50}\n")

        # Create base environment
        env = gym.make(cfg['environment'])

        # Wrap with custom reward
        reward_cfg = cfg.get('reward_config', {})
        env = CustomRewardWrapper(env, cfg=reward_cfg)

        # Create log directories
        log_dir = project_root / "logs" / "custom" / f"{cfg['algorithm']}_trial{trial}"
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
        print(f"Training {cfg['algorithm']} with CUSTOM REWARD on {cfg['environment']}...")
        model.learn(total_timesteps=cfg["timesteps"], callback=cb)

        # Save final model
        save_path = results_dir / f"{cfg['algorithm']}_trial{trial}"
        model.save(str(save_path))
        print(f"\nTrial {trial + 1} completed and saved to {save_path}")

        # Close environment
        env.close()

    print(f"\n{'=' * 60}")
    print(f"All {cfg['num_trials']} custom reward trials completed!")
    print(f"Models saved in: {results_dir}")
    print(f"Logs saved in: {project_root / 'logs' / 'custom'}")
    print(f"{'=' * 60}\n")

    print("\nNext steps:")
    print("1. View training progress: tensorboard --logdir logs/custom/")
    print("2. Evaluate models: python src/evaluate.py")
    print("3. Compare results: python src/main_analysis.py")


if __name__ == '__main__':
    train_custom()