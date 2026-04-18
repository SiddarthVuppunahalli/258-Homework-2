import argparse
import os
import shutil
import uuid
import yaml
from pathlib import Path

def copy_or_symlink(src, dst, mode):
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "symlink":
        if dst.exists():
            dst.unlink()
        os.symlink(src.resolve(), dst)

def merge_split(coco_path, custom_path, out_path, split_name, mode, source_type):
    """
    source_type can be 'custom_only', 'merged'.
    """
    os.makedirs(out_path / 'images' / split_name, exist_ok=True)
    os.makedirs(out_path / 'labels' / split_name, exist_ok=True)
    
    seen_filenames = set()
    
    def process_source(src_path, prefix=""):
        src_images = src_path / 'images' / split_name
        src_labels = src_path / 'labels' / split_name
        if not src_images.exists():
            return
            
        for img_file in src_images.iterdir():
            if not img_file.is_file():
                continue
                
            orig_name = img_file.name
            target_name = orig_name
            if target_name in seen_filenames:
                target_name = f"{prefix}_{uuid.uuid4().hex[:8]}_{orig_name}"
                print(f"Collision detected for {orig_name}. Renamed to {target_name}.")
                
            seen_filenames.add(target_name)
            
            copy_or_symlink(img_file, out_path / 'images' / split_name / target_name, mode)
            
            lbl_file = src_labels / f"{img_file.stem}.txt"
            if lbl_file.exists():
                lbl_target = out_path / 'labels' / split_name / f"{Path(target_name).stem}.txt"
                copy_or_symlink(lbl_file, lbl_target, mode)

    if source_type in ['merged']:
        process_source(coco_path, prefix="coco")
        
    if source_type in ['custom_only', 'merged']:
        process_source(custom_path, prefix="custom")

def main():
    parser = argparse.ArgumentParser(description="Merge datasets.")
    parser.add_argument("--coco-root", required=True)
    parser.add_argument("--custom-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--val-source", choices=["custom", "merged"], default="custom")
    parser.add_argument("--mode", choices=["copy", "symlink"], default="copy")
    args = parser.parse_args()
    
    coco_root = Path(args.coco_root)
    custom_root = Path(args.custom_root)
    out_root = Path(args.output_root)
    
    if out_root.exists():
        shutil.rmtree(out_root)
        
    print(f"Merging training splits (COCO + Custom)...")
    merge_split(coco_root, custom_root, out_root, "train", args.mode, "merged")
    
    print(f"Merging validation splits ({args.val_source})...")
    val_type = "merged" if args.val_source == "merged" else "custom_only"
    merge_split(coco_root, custom_root, out_root, "val", args.mode, val_type)
    
    print("Writing data.yaml...")
    yaml_content = {
        'path': out_root.resolve().as_posix(),
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'backpack', 1: 'bottle', 2: 'chair', 3: 'laptop'}
    }
    with open(out_root / 'data.yaml', 'w') as f:
        yaml.dump(yaml_content, f, sort_keys=False)
        
    print(f"Merge operation completed safely. Output saved to {out_root}")

if __name__ == "__main__":
    main()
