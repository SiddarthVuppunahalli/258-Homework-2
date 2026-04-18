import argparse
import json
import os
from pathlib import Path
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train Improved YOLO11n Model")
    parser.add_argument("--data", type=str, default="data/processed/merged_trainval/data.yaml", help="Path to data YAML")
    parser.add_argument("--epochs", type=int, default=100, help="Increased epochs relative to baseline")
    parser.add_argument("--imgsz", type=int, default=800, help="Increased image size relative to baseline")
    parser.add_argument("--batch", type=int, default=-1, help="Batch size (-1 for AutoBatch)")
    parser.add_argument("--device", type=str, default="", help="Device to run on")
    parser.add_argument("--project", type=str, default="outputs/improved", help="Project name")
    parser.add_argument("--name", type=str, default="run", help="Run name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--weights", type=str, default="yolo11n.pt", help="Pretrained weights file")
    
    # Improved specific hyperparameters
    parser.add_argument("--close-mosaic", type=int, default=15, help="Epochs to disable mosaic augmentation at the end")
    parser.add_argument("--freeze", type=int, default=10, help="Number of backbone layers to freeze")
    
    args = parser.parse_args()

    # Force absolute path to prevent YOLO from hijacking the directory into runs/detect/
    args.project = os.path.abspath(args.project)

    print(f"--- Starting Improved Training ---")
    print(f"Model: {args.weights}")
    print(f"Data: {args.data}")
    print(f"Key Improvements: Epochs={args.epochs}, ImgSize={args.imgsz}, Mosaic Close={args.close_mosaic}, Freeze={args.freeze}")
    
    model = YOLO(args.weights)
    
    train_args = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": args.project,
        "name": args.name,
        "seed": args.seed,
        "deterministic": True,
        "exist_ok": True,
        "close_mosaic": args.close_mosaic
    }
    
    if args.freeze > 0:
        train_args["freeze"] = args.freeze
    
    if args.device:
        train_args["device"] = args.device

    model.train(**train_args)
    
    run_dir = Path(args.project) / args.name
    
    # 1. Export JSON Summary
    summary_json_path = run_dir / "run_summary.json"
    summary = {
        "event": "improved_train_completed",
        "model_weights": args.weights,
        "data_yaml": args.data,
        "epochs_run": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "improvements": {
            "close_mosaic": args.close_mosaic,
            "freeze": args.freeze,
            "epochs_increased": True,
            "data_merged": True
        },
        "best_checkpoint": str((run_dir / "weights" / "best.pt").resolve()),
        "metrics_csv": str((run_dir / "results.csv").resolve())
    }
    with open(summary_json_path, 'w') as f:
        json.dump(summary, f, indent=4)
        
    # 2. Export Markdown Summary
    summary_md_path = Path("outputs") / "improved_run_summary.md"
    summary_md_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_md_path, 'w') as f:
        f.write("# Improved Model Run Summary\n\n")
        f.write("## What Changed Relative to Baseline:\n")
        f.write(f"- **Data**: Shifted from COCO subset to `{args.data}` (Includes our custom domain target data).\n")
        f.write(f"- **Epochs**: Increased to `{args.epochs}` to allow the model more time to adapt to the new domain variance.\n")
        f.write(f"- **Image Size**: Increased to `{args.imgsz}` for better detection of small/distant indoor objects.\n")
        f.write(f"- **Training Augmentation**: `close_mosaic={args.close_mosaic}`. Disables heavy mosaic merging in the final stage to refine bounding boxes.\n")
        f.write(f"- **Transfer Learning Scope**: `freeze={args.freeze}`. Freezes the initial backbone feature extraction layers so gradients focus exclusively on updating the final detection heads to match our 4 custom classes.\n\n")
        f.write("## Expected Output\n")
        f.write("This run should result in significantly higher validation mAP on our custom validation subset compared to the baseline, owing to domain-specific data matching and specialized object sizing.\n")
        
    print(f"\nTraining execution complete.")
    print(f"Metrics mapped to {run_dir}. Summaries written to {summary_json_path} and outputs/improved_run_summary.md")

if __name__ == "__main__":
    main()
