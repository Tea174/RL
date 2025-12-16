import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C, SAC
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def evaluate(model_path, env_id, episodes=10):
    """Evaluate a single trained model"""

    # Load the trained model
    model = DQN.load(model_path)

    # Create environment
    env = gym.make(env_id, render_mode=None)

    episode_rewards = []
    episode_lengths = []

    for episode in range(episodes):
        # Reset environment, initialize episode
        obs, info = env.reset()
        done = False
        episode_reward = 0
        episode_length = 0

        while not done:
            # Predict actions with model (without exploration!!)
            action, _states = model.predict(obs, deterministic=True)

            # Apply action to environment
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Log metrics
            episode_reward += reward
            episode_length += 1

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        print(f"Episode {episode + 1}/{episodes} - Reward: {episode_reward:.2f}, Length: {episode_length}")

    env.close()

    # Summary statistics
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_length = np.mean(episode_lengths)
    std_length = np.std(episode_lengths)

    print(f"\n{'=' * 50}")
    print(f"Evaluation Summary ({episodes} episodes):")
    print(f"  Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"  Mean Length: {mean_length:.2f} ± {std_length:.2f}")
    print(f"  Min Reward:  {np.min(episode_rewards):.2f}")
    print(f"  Max Reward:  {np.max(episode_rewards):.2f}")
    print(f"{'=' * 50}\n")

    return {
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'mean_length': mean_length,
        'std_length': std_length,
        'all_rewards': episode_rewards,
        'all_lengths': episode_lengths
    }


def evaluate_all_trials(env_id="CartPole-v1", algorithm="DQN", episodes=100, mode="baseline"):
    """Evaluate all 3 trials (baseline or custom)"""

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    results_dir = project_root / "results" / mode

    print(f"\n{'=' * 60}")
    print(f"Evaluating {mode.upper()} {algorithm} on {env_id}")
    print(f"{'=' * 60}\n")

    all_results = {}

    for trial in range(3):
        model_path = results_dir / f"{algorithm}_trial{trial}.zip"

        if not model_path.exists():
            print(f"Warning: Model not found at {model_path}")
            continue

        print(f"\n--- Trial {trial} ---")
        results = evaluate(str(model_path), env_id, episodes=episodes)
        all_results[f'trial_{trial}'] = results

    # Aggregate statistics across trials
    if all_results:
        all_mean_rewards = [all_results[f'trial_{i}']['mean_reward'] for i in range(3) if f'trial_{i}' in all_results]

        print(f"\n{'=' * 60}")
        print(f"Overall Performance Across Trials:")
        print(f"  Average Mean Reward: {np.mean(all_mean_rewards):.2f} ± {np.std(all_mean_rewards):.2f}")
        print(f"{'=' * 60}\n")

    return all_results


def visualize_results(results, mode="baseline", save=True):
    """Visualize evaluation results"""

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Plot 1: Rewards across trials
    trials = list(results.keys())
    mean_rewards = [results[t]['mean_reward'] for t in trials]
    std_rewards = [results[t]['std_reward'] for t in trials]

    axes[0].bar(range(len(trials)), mean_rewards, yerr=std_rewards, capsize=5, alpha=0.7)
    axes[0].set_xlabel('Trial')
    axes[0].set_ylabel('Mean Episode Reward')
    axes[0].set_title(f'{mode.capitalize()} - Mean Rewards per Trial')
    axes[0].set_xticks(range(len(trials)))
    axes[0].set_xticklabels([f'Trial {i}' for i in range(len(trials))])
    axes[0].axhline(y=500, color='r', linestyle='--', label='Max Reward', alpha=0.5)
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    # Plot 2: Distribution of rewards for each trial
    for i, trial in enumerate(trials):
        axes[1].hist(results[trial]['all_rewards'], alpha=0.5, label=f'Trial {i}', bins=20)

    axes[1].set_xlabel('Episode Reward')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f'{mode.capitalize()} - Reward Distribution')
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()

    if save:
        script_dir = Path(__file__).resolve().parent
        project_root = script_dir.parent
        plots_dir = project_root / "plots"
        plots_dir.mkdir(exist_ok=True)

        save_path = plots_dir / f"evaluation_{mode}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")

    plt.show()


if __name__ == '__main__':
    # 1. Evaluate baseline
    baseline_results = evaluate_all_trials(
        env_id="CartPole-v1",
        algorithm="DQN",
        episodes=100,
        mode="baseline"
    )
    if baseline_results:
        visualize_results(baseline_results, mode="baseline")

    # 2. Evaluate custom reward
    custom_results = evaluate_all_trials(
        env_id="CartPole-v1",
        algorithm="DQN",
        episodes=100,
        mode="custom"
    )
    if custom_results:
        visualize_results(custom_results, mode="custom")

    # 3. Evaluate extension algorithms
    for algo in ["DQN", "PPO", "A2C"]:
        results = evaluate_all_trials(
            env_id="CartPole-v1",
            algorithm=algo,
            episodes=100,
            mode="algorithm_comparison"
        )
        if results:
            visualize_results(results, mode=f"algorithm_comparison_{algo}")