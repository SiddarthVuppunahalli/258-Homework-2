import argparse
import json
from pathlib import Path
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train Baseline YOLO11n Model")
    parser.add_argument("--data", type=str, default="data/processed/coco_indoor_4cls/data.yaml", help="Path to data YAML")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=-1, help="Batch size (-1 for AutoBatch)")
    parser.add_argument("--device", type=str, default="", help="Device to run on (e.g., '0' for gpu, 'cpu' for cpu)")
    parser.add_argument("--project", type=str, default="outputs/baseline", help="Project name (base output dir)")
    parser.add_argument("--name", type=str, default="run", help="Run name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--weights", type=str, default="yolo11n.pt", help="Pretrained weights file")
    args = parser.parse_args()

    # Force absolute path to prevent YOLO from hijacking the directory into runs/detect/
    args.project = os.path.abspath(args.project)

    print(f"--- Starting Baseline Training ---")
    print(f"Model: {args.weights}")
    print(f"Data: {args.data}")
    
    # Load model (Download weights if not present locally)
    model = YOLO(args.weights)
    
    # Train
    train_args = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": args.project,
        "name": args.name,
        "seed": args.seed,
        "deterministic": True,
        "exist_ok": True  # Allows restarting/resuming safely over the same output dir during experimentation
    }
    
    if args.device:
        train_args["device"] = args.device

    model.train(**train_args)
    
    # Export execution summary
    run_dir = Path(args.project) / args.name
    summary_path = run_dir / "run_summary.json"
    
    summary = {
        "event": "baseline_train_completed",
        "model_weights": args.weights,
        "data_yaml": args.data,
        "epochs_run": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "best_checkpoint": str((run_dir / "weights" / "best.pt").resolve()),
        "metrics_csv": str((run_dir / "results.csv").resolve())
    }
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
        
    print(f"\nTraining execution complete.")
    print(f"Metrics, weights, and run summary saved to {run_dir}")

if __name__ == "__main__":
    main()
