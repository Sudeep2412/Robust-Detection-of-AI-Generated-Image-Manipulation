"""
Master Post-Processing Runner
Runs the entire post-training pipeline in sequence:
  1. Full evaluation on Forensics-Bench data
  2. Generate publication-quality visualizations
  3. Grad-CAM attention maps
  4. Model export for deployment
  5. Generate LaTeX-ready results tables
"""
import os
import sys
import subprocess
import argparse

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(PROJECT_ROOT, 'venv', 'Scripts', 'python.exe')

# Fall back to system python if venv not found
if not os.path.exists(VENV_PYTHON):
    VENV_PYTHON = sys.executable


def run_step(name, script, args_list):
    """Run a post-processing step."""
    print(f"\n{'='*60}")
    print(f"  STEP: {name}")
    print(f"{'='*60}")
    
    cmd = [VENV_PYTHON, script] + args_list
    print(f"  CMD: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    
    if result.returncode == 0:
        print(f"\n  ✓ {name} completed successfully.")
    else:
        print(f"\n  ✗ {name} failed (exit code {result.returncode}).")
    
    return result.returncode


def generate_latex_table(results_csv, output_path):
    """Convert per-generator CSV results to a LaTeX table for the paper."""
    import csv
    
    if not os.path.exists(results_csv):
        print(f"⚠ Results CSV not found: {results_csv}")
        return
    
    rows = []
    with open(results_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    
    with open(output_path, 'w') as f:
        f.write("% Auto-generated LaTeX table from post-processing pipeline\n")
        f.write("\\begin{table}[H]\n")
        f.write("\\centering\n")
        f.write("\\caption{Per-Generator Detection Results on Forensics-Bench}\n")
        f.write("\\label{tab:per_gen_results}\n")
        f.write("\\small\n")
        f.write("\\begin{tabular}{lccc}\n")
        f.write("\\toprule\n")
        f.write("\\textbf{Generator/Source} & \\textbf{Count} & \\textbf{Accuracy} & \\textbf{AUC} \\\\\n")
        f.write("\\midrule\n")
        
        for row in rows:
            gen = row['Generator/Source'].replace('_', '\\_')
            count = row['Count']
            acc = row['Accuracy']
            auc = row['AUC']
            f.write(f"{gen} & {count} & {acc} & {auc} \\\\\n")
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print(f"✓ LaTeX table saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Master Post-Processing Runner")
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best_model.pth',
                        help="Path to the best trained model checkpoint")
    parser.add_argument('--data_dir', type=str, default='.',
                        help="Root directory containing image datasets")
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--skip_eval', action='store_true', help="Skip evaluation step")
    parser.add_argument('--skip_viz', action='store_true', help="Skip visualization step")
    parser.add_argument('--skip_gradcam', action='store_true', help="Skip Grad-CAM step")
    parser.add_argument('--skip_export', action='store_true', help="Skip model export step")
    
    args = parser.parse_args()
    
    results_dir = os.path.join(PROJECT_ROOT, 'results')
    figures_dir = os.path.join(results_dir, 'figures')
    exports_dir = os.path.join(PROJECT_ROOT, 'exports')
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(exports_dir, exist_ok=True)
    
    print("╔═══════════════════════════════════════════════════════╗")
    print("║   DUAL-BRANCH DEEPFAKE DETECTOR                     ║")
    print("║   POST-TRAINING PIPELINE                             ║")
    print("╚═══════════════════════════════════════════════════════╝")
    print(f"\n  Checkpoint : {args.checkpoint}")
    print(f"  Data Dir   : {args.data_dir}")
    print(f"  Results    : {results_dir}")
    
    # Step 1: Full Evaluation
    if not args.skip_eval:
        run_step("Full Evaluation on Forensics-Bench", 
                 os.path.join(PROJECT_ROOT, 'postprocess', 'evaluate_full.py'),
                 ['--data_dir', args.data_dir,
                  '--checkpoint', args.checkpoint,
                  '--output_dir', results_dir,
                  '--batch_size', str(args.batch_size),
                  '--workers', str(args.workers)])
    
    # Step 2: Generate Visualizations
    if not args.skip_viz:
        ckpt_name = os.path.basename(args.checkpoint).replace('.pth', '')
        json_path = os.path.join(results_dir, f'{ckpt_name}_full_results.json')
        run_step("Generate Visualizations",
                 os.path.join(PROJECT_ROOT, 'postprocess', 'visualize_results.py'),
                 ['--results_json', json_path,
                  '--output_dir', figures_dir])
    
    # Step 3: Grad-CAM Attention Maps
    if not args.skip_gradcam:
        run_step("Grad-CAM Attention Visualization",
                 os.path.join(PROJECT_ROOT, 'postprocess', 'gradcam.py'),
                 ['--checkpoint', args.checkpoint,
                  '--data_dir', args.data_dir,
                  '--output_dir', figures_dir,
                  '--num_samples', '3'])
    
    # Step 4: Model Export
    if not args.skip_export:
        run_step("Model Export (Clean + TorchScript + ONNX)",
                 os.path.join(PROJECT_ROOT, 'postprocess', 'export_model.py'),
                 ['--checkpoint', args.checkpoint,
                  '--output_dir', exports_dir,
                  '--skip_onnx'])  # ONNX often needs extra deps, skip if not installed
    
    # Step 5: LaTeX table generation
    print(f"\n{'='*60}")
    print(f"  STEP: Generate LaTeX Results Table")
    print(f"{'='*60}")
    
    ckpt_name = os.path.basename(args.checkpoint).replace('.pth', '')
    csv_path = os.path.join(results_dir, f'{ckpt_name}_per_generator_results.csv')
    latex_path = os.path.join(results_dir, 'results_table.tex')
    generate_latex_table(csv_path, latex_path)
    
    # Final Summary
    print("\n" + "╔" + "═"*57 + "╗")
    print("║   POST-PROCESSING COMPLETE                            ║")
    print("╠" + "═"*57 + "╣")
    print(f"║  Results   → {results_dir:<42s}║")
    print(f"║  Figures   → {figures_dir:<42s}║")
    print(f"║  Exports   → {exports_dir:<42s}║")
    print("╚" + "═"*57 + "╝")


if __name__ == '__main__':
    main()
