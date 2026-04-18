import argparse
import os
from pathlib import Path
from collections import defaultdict
import sys

def validate_dataset(dataset_root, splits, allow_empty_labels):
    root = Path(dataset_root)
    if not root.exists():
        print(f"Error: dataset root {root} does not exist.")
        return False
        
    all_good = True
    
    for split in splits:
        img_dir = root / 'images' / split
        lbl_dir = root / 'labels' / split
        
        if not img_dir.exists():
            print(f"Warning: split directory missing: {img_dir}")
            continue
            
        print(f"--- Validating split: {split} ---")
        
        img_count = 0
        lbl_count = 0
        empty_lbl_count = 0
        bad_file_count = 0
        class_freq = defaultdict(int)
        
        for img_path in img_dir.iterdir():
            if not img_path.is_file() or img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue
                
            img_count += 1
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            
            if not lbl_path.exists():
                if not allow_empty_labels:
                    print(f"Error: Missing label for {img_path.name}")
                    bad_file_count += 1
                    all_good = False
                else:
                    empty_lbl_count += 1
                continue
                
            lbl_count += 1
            try:
                with open(lbl_path, 'r') as f:
                    lines = f.readlines()
                    if not lines:
                        empty_lbl_count += 1
                        if not allow_empty_labels:
                            print(f"Error: Empty label file {lbl_path.name}")
                            bad_file_count += 1
                            all_good = False
                        continue
                        
                    for line_idx, line in enumerate(lines):
                        line = line.strip()
                        if not line:
                            continue
                            
                        parts = line.split()
                        if len(parts) != 5:
                            print(f"Error: Malformed row in {lbl_path.name} line {line_idx+1}: {line}")
                            bad_file_count += 1
                            all_good = False
                            continue
                            
                        c_id = int(parts[0])
                        x_c, y_c, w, h = map(float, parts[1:])
                        
                        if c_id < 0 or c_id > 3:
                            print(f"Error: Class ID out of range 0..3 in {lbl_path.name} line {line_idx+1}: {c_id}")
                            bad_file_count += 1
                            all_good = False
                            
                        if not (0.0 <= x_c <= 1.0) or not (0.0 <= y_c <= 1.0):
                            print(f"Error: Bbox center not normalized in {lbl_path.name} line {line_idx+1}: {x_c}, {y_c}")
                            bad_file_count += 1
                            all_good = False
                            
                        if w <= 0.0 or h <= 0.0:
                            print(f"Error: Width/Height not positive in {lbl_path.name} line {line_idx+1}: {w}, {h}")
                            bad_file_count += 1
                            all_good = False
                        elif w > 1.05 or h > 1.05:
                            print(f"Warning: Width/Height > 1.0 in {lbl_path.name} line {line_idx+1}: {w}, {h}")
                            
                        class_freq[c_id] += 1
            except Exception as e:
                print(f"Error: Failed to read {lbl_path.name}: {e}")
                bad_file_count += 1
                all_good = False

        print(f"Summary for {split}:")
        print(f"  Images: {img_count}")
        print(f"  Labels: {lbl_count}")
        print(f"  Empty labels: {empty_lbl_count}")
        print(f"  Bad files: {bad_file_count}")
        print(f"  Class frequencies:")
        for c in range(4):
            if c in class_freq:
                print(f"    Class {c}: {class_freq[c]}")
            else:
                print(f"    Class {c}: 0")
        print()
            
    return all_good

def main():
    parser = argparse.ArgumentParser(description="Validate a YOLO dataset.")
    parser.add_argument("--dataset-root", required=True, help="Path to dataset root")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="Splits to validate")
    parser.add_argument("--allow-empty-labels", action="store_true", help="Allow missing or empty label files")
    args = parser.parse_args()
    
    success = validate_dataset(args.dataset_root, args.splits, args.allow_empty_labels)
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()
