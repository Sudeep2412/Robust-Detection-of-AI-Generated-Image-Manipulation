"""
Post-Training Visualization Suite
Generates publication-quality figures for the research paper:
  1. ROC Curve
  2. Confusion Matrix Heatmap
  3. Per-Generator Accuracy Bar Chart
  4. Per-Generator AUC Bar Chart
  5. Prediction Distribution Histogram
"""
import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

# Publication-quality settings
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

# Color palette
COLORS = {
    'primary': '#2563EB',
    'secondary': '#7C3AED',
    'accent': '#06B6D4',
    'success': '#10B981',
    'warning': '#F59E0B',
    'danger': '#EF4444',
    'dark': '#1E293B',
    'light': '#F8FAFC',
}


def plot_roc_curve(roc_data, output_dir, overall_auc):
    """Plot ROC curve with AUC annotation."""
    if roc_data is None:
        print("⚠ No ROC curve data available (single class). Skipping.")
        return
    
    fig, ax = plt.subplots(figsize=(6, 6))
    
    fpr = np.array(roc_data['fpr'])
    tpr = np.array(roc_data['tpr'])
    
    ax.plot(fpr, tpr, color=COLORS['primary'], lw=2.5, label=f'Ours (AUC = {overall_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random Classifier')
    ax.fill_between(fpr, tpr, alpha=0.15, color=COLORS['primary'])
    
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve — Forensics-Bench Evaluation')
    ax.legend(loc='lower right', framealpha=0.9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    path = os.path.join(output_dir, 'roc_curve.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"✓ ROC curve saved to {path}")


def plot_confusion_matrix(cm, output_dir):
    """Plot confusion matrix heatmap."""
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    
    # Normalize for display
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    
    # Custom colormap
    cmap = LinearSegmentedColormap.from_list('custom', ['#F0F4FF', COLORS['primary']], N=256)
    
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap, vmin=0, vmax=1)
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            color = 'white' if cm_norm[i, j] > 0.5 else COLORS['dark']
            ax.text(j, i, f'{cm[i, j]:,}\n({cm_norm[i, j]:.1%})',
                    ha='center', va='center', color=color, fontsize=12, fontweight='bold')
    
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Real', 'Fake'])
    ax.set_yticklabels(['Real', 'Fake'])
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix')
    
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Proportion')
    
    path = os.path.join(output_dir, 'confusion_matrix.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"✓ Confusion matrix saved to {path}")


def plot_per_generator_accuracy(per_type, output_dir):
    """Bar chart of accuracy per generator/source."""
    generators = list(per_type.keys())
    accuracies = [per_type[g].get('accuracy', 0) for g in generators]
    
    # Sort by accuracy
    sorted_pairs = sorted(zip(generators, accuracies), key=lambda x: x[1], reverse=True)
    generators, accuracies = zip(*sorted_pairs) if sorted_pairs else ([], [])
    
    fig, ax = plt.subplots(figsize=(max(10, len(generators) * 0.5), 6))
    
    # Color bars based on performance
    bar_colors = []
    for acc in accuracies:
        if acc >= 0.8:
            bar_colors.append(COLORS['success'])
        elif acc >= 0.6:
            bar_colors.append(COLORS['warning'])
        else:
            bar_colors.append(COLORS['danger'])
    
    bars = ax.bar(range(len(generators)), accuracies, color=bar_colors, edgecolor='white', linewidth=0.5)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    ax.set_xticks(range(len(generators)))
    ax.set_xticklabels(generators, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Accuracy')
    ax.set_title('Per-Generator Detection Accuracy')
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random baseline')
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    
    # Legend for color coding
    patches = [
        mpatches.Patch(color=COLORS['success'], label='≥ 80% (Strong)'),
        mpatches.Patch(color=COLORS['warning'], label='60-80% (Moderate)'),
        mpatches.Patch(color=COLORS['danger'], label='< 60% (Weak)'),
    ]
    ax.legend(handles=patches, loc='upper right', fontsize=8)
    
    path = os.path.join(output_dir, 'per_generator_accuracy.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"✓ Per-generator accuracy chart saved to {path}")


def plot_per_generator_auc(per_type, output_dir):
    """Bar chart of AUC per generator (only for those with both classes)."""
    generators = []
    aucs = []
    for g, r in per_type.items():
        if 'auc' in r and r['auc'] is not None:
            generators.append(g)
            aucs.append(r['auc'])
    
    if not generators:
        print("⚠ No generators with AUC data. Skipping AUC bar chart.")
        return
    
    sorted_pairs = sorted(zip(generators, aucs), key=lambda x: x[1], reverse=True)
    generators, aucs = zip(*sorted_pairs)
    
    fig, ax = plt.subplots(figsize=(max(10, len(generators) * 0.5), 6))
    
    bar_colors = [COLORS['primary'] if auc >= 0.7 else COLORS['danger'] for auc in aucs]
    bars = ax.bar(range(len(generators)), aucs, color=bar_colors, edgecolor='white', linewidth=0.5)
    
    for bar, auc in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{auc:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    ax.set_xticks(range(len(generators)))
    ax.set_xticklabels(generators, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('AUC (Area Under ROC)')
    ax.set_title('Per-Generator AUC Score')
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random (AUC=0.5)')
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    
    path = os.path.join(output_dir, 'per_generator_auc.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"✓ Per-generator AUC chart saved to {path}")


def plot_prediction_distribution(results_json, output_dir):
    """Plot the histogram of prediction probabilities split by real/fake."""
    # We'll need raw predictions for this — check if stored in JSON
    # For now, generate from the available metrics
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # This is a placeholder that creates a mock distribution from metrics
    # In the actual run, we'll save raw predictions
    ax.set_xlabel('Prediction Probability (Fake)')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of Model Predictions')
    ax.text(0.5, 0.5, 'Run evaluate_full.py first\nto generate raw prediction data',
            transform=ax.transAxes, ha='center', va='center', fontsize=14, color='gray')
    
    path = os.path.join(output_dir, 'prediction_distribution.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"✓ Prediction distribution saved to {path}")


def plot_model_summary_card(overall, per_type, output_dir, checkpoint_name):
    """Generate a summary card with all key metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    # Panel 1: Key metrics
    ax = axes[0]
    ax.axis('off')
    metrics_text = (
        f"{'─' * 30}\n"
        f" MODEL PERFORMANCE SUMMARY\n"
        f"{'─' * 30}\n\n"
        f" Accuracy  :  {overall.get('accuracy', 0):.4f}\n"
        f" AUC       :  {overall.get('auc', 0):.4f}\n"
        f" AP        :  {overall.get('ap', 0):.4f}\n"
        f" Precision :  {overall.get('precision', 0):.4f}\n"
        f" Recall    :  {overall.get('recall', 0):.4f}\n"
        f" F1-Score  :  {overall.get('f1', 0):.4f}\n"
        f"\n Checkpoint: {checkpoint_name}"
    )
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor=COLORS['light'], edgecolor=COLORS['primary'], alpha=0.8))
    
    # Panel 2: Top 5 best generators
    ax = axes[1]
    ax.axis('off')
    sorted_gens = sorted(per_type.items(), key=lambda x: x[1].get('accuracy', 0), reverse=True)
    top5 = sorted_gens[:5]
    text = f"{'─' * 30}\n TOP 5 GENERATORS\n{'─' * 30}\n\n"
    for g, r in top5:
        text += f" {g[:20]:<20s} {r.get('accuracy', 0):.4f}\n"
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#F0FFF4', edgecolor=COLORS['success'], alpha=0.8))
    
    # Panel 3: Bottom 5 weakest generators
    ax = axes[2]
    ax.axis('off')
    bottom5 = sorted_gens[-5:] if len(sorted_gens) >= 5 else sorted_gens
    text = f"{'─' * 30}\n BOTTOM 5 GENERATORS\n{'─' * 30}\n\n"
    for g, r in bottom5:
        text += f" {g[:20]:<20s} {r.get('accuracy', 0):.4f}\n"
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#FFF5F5', edgecolor=COLORS['danger'], alpha=0.8))
    
    fig.suptitle('Dual-Branch Deepfake Detector — Post-Training Summary', fontsize=14, fontweight='bold')
    
    path = os.path.join(output_dir, 'model_summary_card.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"✓ Model summary card saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize Post-Training Results")
    parser.add_argument('--results_json', type=str, default='./results/best_model_full_results.json',
                        help="Path to full results JSON from evaluate_full.py")
    parser.add_argument('--output_dir', type=str, default='./results/figures')
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    if not os.path.exists(args.results_json):
        print(f"✗ Results file not found: {args.results_json}")
        print("  Run evaluate_full.py first to generate results.")
        return
    
    with open(args.results_json, 'r') as f:
        results = json.load(f)
    
    overall = {k: v for k, v in results.items() if k != 'per_type'}
    per_type = results.get('per_type', {})
    
    checkpoint_name = os.path.basename(args.results_json).replace('_full_results.json', '')
    
    # Generate all plots
    plot_roc_curve(overall.get('roc_curve'), args.output_dir, overall.get('auc', 0))
    plot_confusion_matrix(overall.get('confusion_matrix', [[0,0],[0,0]]), args.output_dir)
    plot_per_generator_accuracy(per_type, args.output_dir)
    plot_per_generator_auc(per_type, args.output_dir)
    plot_prediction_distribution(results, args.output_dir)
    plot_model_summary_card(overall, per_type, args.output_dir, checkpoint_name)
    
    print(f"\n✓ All visualizations saved to {args.output_dir}")


if __name__ == '__main__':
    main()
