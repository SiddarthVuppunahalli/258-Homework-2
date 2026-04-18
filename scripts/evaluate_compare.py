import argparse
import json
import os
from pathlib import Path
from datetime import datetime
import yaml
from ultralytics import YOLO

def create_test_yaml(test_root_str, output_yaml_path):
    # Dynamically generate a config file specifically targeting the custom test set
    # We map 'val' strictly to 'images/test' to forcefully evaluate on the held-out test set
    test_root = Path(test_root_str).resolve().as_posix()
    
    yaml_content = {
        'path': test_root,
        'train': 'images/test', # Dummy
        'val': 'images/test',   # The true evaluation target
        'names': {
            0: 'backpack',
            1: 'bottle',
            2: 'chair',
            3: 'laptop'
        }
    }
    with open(output_yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, sort_keys=False)

def main():
    parser = argparse.ArgumentParser(description="Evaluate and Compare YOLO Models on Test Set")
    parser.add_argument("--baseline", type=str, default="outputs/baseline/run/weights/best.pt", help="Path to baseline model weights")
    parser.add_argument("--improved", type=str, default="outputs/improved/run/weights/best.pt", help="Path to improved model weights")
    parser.add_argument("--test-root", type=str, default="data/custom_dataset", help="Root directory of the custom dataset")
    parser.add_argument("--output-dir", type=str, default="outputs/comparisons", help="Directory to save evaluation results")
    parser.add_argument("--imgsz", type=int, default=800, help="Evaluation image size (recommended highest used in training)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Setup Data config
    test_yaml_path = out_dir / "test_config.yaml"
    create_test_yaml(args.test_root, test_yaml_path)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dict = {
        "timestamp": timestamp,
        "test_dataset": args.test_root,
        "baseline_weights": args.baseline,
        "improved_weights": args.improved,
        "models": {}
    }

    models = {
        "Baseline": args.baseline,
        "Improved": args.improved
    }

    # 2. Evaluate Models
    for model_name, weights_path in models.items():
        print(f"\n{'='*50}\nEvaluating Model: {model_name}\n{'='*50}")
        if not os.path.exists(weights_path):
            print(f"Warning: Weights not found at {weights_path}. Skipping.")
            continue
            
        model = YOLO(weights_path)
        
        # YOLO smartly auto-selects CPU if CUDA isn't available!
        # Evaluation is extremely fast, taking only ~10 seconds on CPU.
        metrics = model.val(
            data=str(test_yaml_path),
            imgsz=args.imgsz,
            split="val", # Maps to images/test per our generated YAML
            project=str(out_dir),
            name=f"{model_name}_{timestamp}"
        )
        
        # Extract Ultralytics raw metrics
        results_dict["models"][model_name] = {
            "mAP50": float(metrics.box.map50),
            "mAP75": float(metrics.box.map75),
            "mAP50_95": float(metrics.box.map),
            "per_class_ap50_95": {str(klass): float(metrics.box.maps[idx]) for idx, klass in enumerate(metrics.names.values())}
        }

    # 3. Export JSON
    json_export_path = out_dir / f"evaluation_{timestamp}.json"
    with open(json_export_path, 'w') as f:
        json.dump(results_dict, f, indent=4)
        
    print(f"\nEvaluation successfully exported to {json_export_path}")
    print("Run `export_results.py` next to generate your metrics graphs and complete your markdown reports!")

if __name__ == "__main__":
    main()
