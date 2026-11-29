import os
import json
import glob
import matplotlib.pyplot as plt
import argparse

def get_latest_exp_dir(base_dir):
    exp_dirs = glob.glob(os.path.join(base_dir, "exp_*"))
    if not exp_dirs:
        return None
    # Sort by modification time or name
    exp_dirs.sort(reverse=True)
    return exp_dirs[0]

def plot_anytime_behavior(exp_dir):
    # Find all history files
    history_files = glob.glob(os.path.join(exp_dir, "*_history.json"))
    
    if not history_files:
        print(f"No history files found in {exp_dir}")
        return

    # Group files by round
    rounds_data = {}
    for f in history_files:
        basename = os.path.basename(f)
        # Expected format: round_X_solver_generation_history.json
        parts = basename.split('_')
        if len(parts) >= 3 and parts[0] == 'round':
            round_idx = int(parts[1])
            agent_type = parts[2] # 'solver' or 'problem'
            
            if round_idx not in rounds_data:
                rounds_data[round_idx] = {}
            
            rounds_data[round_idx][agent_type] = f

    if not rounds_data:
        print("Could not parse round data from filenames.")
        return

    num_rounds = len(rounds_data)
    fig, axes = plt.subplots(num_rounds, 2, figsize=(15, 5 * num_rounds))
    
    if num_rounds == 1:
        axes = [axes] # Make it 2D array-like for consistency

    for round_idx in sorted(rounds_data.keys()):
        ax_row = axes[round_idx - 1]
        
        # Plot Problem (Maximization)
        if 'problem' in rounds_data[round_idx]:
            prob_file = rounds_data[round_idx]['problem']
            with open(prob_file, 'r') as f:
                history_list = json.load(f)
            
            bsf_history = []
            current_bsf = -float('inf')
            eval_count = []
            total_evals = 0
            
            for gen_data in history_list:
                for ind in gen_data.get('individuals', []):
                    total_evals += 1
                    fitness = ind.get('fitness', -float('inf'))
                    if fitness > current_bsf:
                        current_bsf = fitness
                    bsf_history.append(current_bsf)
                    eval_count.append(total_evals)
                
            if bsf_history:
                ax_row[0].plot(eval_count, bsf_history, color='blue', linewidth=2)
            ax_row[0].set_title(f"Round {round_idx} - Problem Anytime Behavior (Maximize)")
            ax_row[0].set_xlabel("Cumulative Individuals")
            ax_row[0].set_ylabel("Best-So-Far Fitness")
            ax_row[0].grid(True, linestyle='--', alpha=0.7)

        # Plot Solver (Minimization)
        if 'solver' in rounds_data[round_idx]:
            solver_file = rounds_data[round_idx]['solver']
            with open(solver_file, 'r') as f:
                history_list = json.load(f)
            
            bsf_history = []
            current_bsf = float('inf')
            eval_count = []
            total_evals = 0
            
            for gen_data in history_list:
                for ind in gen_data.get('individuals', []):
                    total_evals += 1
                    fitness = ind.get('fitness', float('inf'))
                    if fitness < current_bsf:
                        current_bsf = fitness
                    bsf_history.append(current_bsf)
                    eval_count.append(total_evals)
                
            if bsf_history:
                ax_row[1].plot(eval_count, bsf_history, color='red', linewidth=2)
            ax_row[1].set_title(f"Round {round_idx} - Solver Anytime Behavior (Minimize)")
            ax_row[1].set_xlabel("Cumulative Individuals")
            ax_row[1].set_ylabel("Best-So-Far Fitness")
            ax_row[1].grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    
    # Save the plot in the validation folder
    save_path = os.path.join(os.path.dirname(__file__), f"anytime_behavior_{os.path.basename(exp_dir)}.png")
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved successfully at: {save_path}")
    
    # Optional: plt.show() # Uncomment if running in interactive environment

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Plot anytime behavior of EAO experiments.")
    parser.add_argument('--exp_dir', type=str, default=None, help="Path to the experiment directory. Defaults to the most recent one.")
    args = parser.parse_args()
    
    base_results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))
    
    target_exp_dir = args.exp_dir
    if target_exp_dir is None:
        target_exp_dir = get_latest_exp_dir(base_results_dir)
        print(f"Auto-selected latest experiment: {target_exp_dir}")
        
    if target_exp_dir and os.path.exists(target_exp_dir):
        plot_anytime_behavior(target_exp_dir)
    else:
        print(f"Experiment directory not found: {target_exp_dir}")
