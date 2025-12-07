import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from evaluate import evaluate  # Changed from evaluate_model to evaluate
import seaborn as sns

sns.set_style("whitegrid")


def compare_baseline_vs_custom():
    """Compare baseline and custom reward performance"""

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    baseline_results = []
    custom_results = []

    # Evaluate baseline models
    print("Evaluating Baseline Models...")
    for trial in range(3):
        model_path = project_root / "results" / "baseline" / f"DQN_trial{trial}.zip"

        if not model_path.exists():
            print(f"Warning: Baseline model trial {trial} not found!")
            continue

        results = evaluate(str(model_path), "CartPole-v1", episodes=100)  # Changed n_episodes to episodes
        baseline_results.append(results['mean_reward'])

    # Evaluate custom reward models
    print("\nEvaluating Custom Reward Models...")
    for trial in range(3):
        model_path = project_root / "results" / "custom" / f"DQN_trial{trial}.zip"

        if not model_path.exists():
            print(f"Warning: Custom model trial {trial} not found!")
            continue

        results = evaluate(str(model_path), "CartPole-v1", episodes=100)  # Changed n_episodes to episodes
        custom_results.append(results['mean_reward'])

    # Check if we have results to compare
    if not baseline_results or not custom_results:
        print("\nError: Missing trained models. Please train both baseline and custom models first.")
        return

    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(baseline_results))
    width = 0.35

    ax.bar(x - width / 2, baseline_results, width, label='Baseline', alpha=0.8, color='steelblue')
    ax.bar(x + width / 2, custom_results, width, label='Custom Reward', alpha=0.8, color='coral')

    ax.set_xlabel('Trial', fontsize=12)
    ax.set_ylabel('Mean Episode Reward', fontsize=12)
    ax.set_title('Baseline vs Custom Reward Performance', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Trial {i}' for i in range(len(baseline_results))])
    ax.axhline(y=500, color='red', linestyle='--', label='Max Reward (500)', alpha=0.6, linewidth=2)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()

    # Save plot
    plots_dir = project_root / "plots"
    plots_dir.mkdir(exist_ok=True)
    save_path = plots_dir / "baseline_vs_custom.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")

    # Print statistics
    print(f"\n{'=' * 60}")
    print("PERFORMANCE COMPARISON")
    print(f"{'=' * 60}")
    print(f"Baseline - Mean: {np.mean(baseline_results):.2f} ± {np.std(baseline_results):.2f}")
    print(f"           Min:  {np.min(baseline_results):.2f}, Max: {np.max(baseline_results):.2f}")
    print(f"\nCustom   - Mean: {np.mean(custom_results):.2f} ± {np.std(custom_results):.2f}")
    print(f"           Min:  {np.min(custom_results):.2f}, Max: {np.max(custom_results):.2f}")

    # Calculate improvement
    improvement = ((np.mean(custom_results) - np.mean(baseline_results)) / np.mean(baseline_results)) * 100
    print(f"\nImprovement: {improvement:+.2f}%")
    print(f"{'=' * 60}\n")

    plt.show()


if __name__ == '__main__':
    compare_baseline_vs_custom()