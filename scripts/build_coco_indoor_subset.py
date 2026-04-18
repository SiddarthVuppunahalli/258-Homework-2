import argparse
import os
import json
import csv
import shutil
import random
import yaml
from pathlib import Path

try:
    from pycocotools.coco import COCO
except ImportError:
    print("Error: pycocotools not found. Please install via 'pip install pycocotools'.")
    exit(1)

TARGET_CLASSES = {
    'backpack': 0,
    'bottle': 1,
    'chair': 2,
    'laptop': 3
}

OUTDOOR_CLASSES = {'car', 'bus', 'truck', 'traffic light', 'stop sign', 'boat'}

def setup_args():
    parser = argparse.ArgumentParser(description="Build COCO indoor subset in YOLO format.")
    parser.add_argument("--ann-train", type=str, help="Path to instances_train2017.json")
    parser.add_argument("--ann-val", type=str, help="Path to instances_val2017.json")
    parser.add_argument("--images-train", type=str, help="Path to train2017 images folder")
    parser.add_argument("--images-val", type=str, help="Path to val2017 images folder")
    parser.add_argument("--output-root", type=str, required=True, help="Output directory path")
    parser.add_argument("--mode", type=str, choices=["copy", "symlink"], default="copy", help="How to transfer images")
    parser.add_argument("--max-train", type=int, help="Maximum number of train images to keep")
    parser.add_argument("--max-val", type=int, help="Maximum number of val images to keep")
    parser.add_argument("--min-box-area", type=float, default=0.0, help="Minimum bounding box area to keep")
    parser.add_argument("--indoor-bias", action="store_true", help="Enable semantic scoring to prefer indoor images")
    parser.add_argument("--max-chair-only", type=int, help="Cap chair-only images")
    parser.add_argument("--max-bottle-only", type=int, help="Cap bottle-only images")
    parser.add_argument("--dry-run", action="store_true", help="Do not write files, just print summary")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for tie-breaking/shuffling")
    return parser.parse_args()

def process_split(split_name, ann_path, img_dir, max_imgs, args, stats_accumulator):
    if not ann_path:
        return []
    
    print(f"Loading {split_name} annotations from {ann_path}...")
    coco = COCO(ann_path)
    
    cat_ids = []
    cat_to_target_id = {}
    for cat_name, tgt_id in TARGET_CLASSES.items():
        ids = coco.getCatIds(catNms=[cat_name])
        if not ids:
            print(f"Warning: Category '{cat_name}' not found in {ann_path}")
            continue
        cat_ids.extend(ids)
        cat_to_target_id[ids[0]] = tgt_id
    
    outdoor_cat_ids = []
    if args.indoor_bias:
        outdoor_ids = coco.getCatIds(catNms=list(OUTDOOR_CLASSES))
        outdoor_cat_ids.extend(outdoor_ids)
    
    img_ids = set()
    for cid in cat_ids:
        img_ids.update(coco.getImgIds(catIds=[cid]))
    
    kept_images = []
    
    for img_id in list(img_ids):
        img_info = coco.loadImgs([img_id])[0]
        ann_ids = coco.getAnnIds(imgIds=[img_id], catIds=cat_ids, iscrowd=False)
        anns = coco.loadAnns(ann_ids)
        
        valid_anns = []
        class_presence = set()
        all_small = True
        
        for ann in anns:
            if ann.get('iscrowd', 0) == 1:
                stats_accumulator['skipped_crowd'] += 1
                continue
            
            bbox = ann['bbox'] # [x_min, y_min, width, height]
            if len(bbox) != 4:
                continue
            
            x, y, w, h = bbox
            if w <= 0 or h <= 0:
                stats_accumulator['skipped_invalid_dim'] += 1
                continue
                
            area = w * h
            if area < args.min_box_area:
                stats_accumulator['skipped_small_area'] += 1
                continue
                
            target_class_id = cat_to_target_id[ann['category_id']]
            valid_anns.append({
                'class_id': target_class_id,
                'bbox': bbox
            })
            class_presence.add(target_class_id)
            if area >= 1000:
                all_small = False
        
        if not valid_anns:
            continue
            
        score = 0
        if args.indoor_bias:
            if 2 in class_presence and 3 in class_presence:
                score += 3
            if len(class_presence) >= 2:
                score += 2
            score += (len(valid_anns) - 1)
            
            out_ann_ids = coco.getAnnIds(imgIds=[img_id], catIds=outdoor_cat_ids)
            if out_ann_ids:
                score -= 2
                
            if all_small:
                score -= 1
                
        if args.max_chair_only is not None and class_presence == {2}:
            if stats_accumulator.setdefault('chair_only', 0) >= args.max_chair_only:
                continue
            stats_accumulator['chair_only'] += 1
            
        if args.max_bottle_only is not None and class_presence == {1}:
            if stats_accumulator.setdefault('bottle_only', 0) >= args.max_bottle_only:
                continue
            stats_accumulator['bottle_only'] += 1
                
        tiebreaker = random.random()
        
        kept_images.append({
            'img_id': img_id,
            'file_name': img_info['file_name'],
            'width': img_info['width'],
            'height': img_info['height'],
            'anns': valid_anns,
            'score': score,
            'tiebreaker': tiebreaker,
            'split': split_name,
            'img_dir': img_dir
        })
        
    if args.indoor_bias:
        kept_images.sort(key=lambda x: (x['score'], x['tiebreaker']), reverse=True)
    else:
        random.shuffle(kept_images)
        
    if max_imgs is not None and len(kept_images) > max_imgs:
        kept_images = kept_images[:max_imgs]
        
    return kept_images

def write_yolo_labels(kept_images, split, run_stats, args):
    if args.dry_run:
        return
        
    out_img_dir = os.path.join(args.output_root, 'images', split)
    out_lbl_dir = os.path.join(args.output_root, 'labels', split)
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)
    
    for item in kept_images:
        in_img_path = os.path.join(item['img_dir'], item['file_name']) if item['img_dir'] else None
        out_img_path = os.path.join(out_img_dir, item['file_name'])
        
        if in_img_path and os.path.exists(in_img_path):
            if args.mode == "copy":
                shutil.copy2(in_img_path, out_img_path)
            elif args.mode == "symlink":
                if os.path.exists(out_img_path):
                    os.remove(out_img_path)
                os.symlink(os.path.abspath(in_img_path), out_img_path)
        else:
            print(f"Warning: Image file {in_img_path} missing.")
            
        img_w = item['width']
        img_h = item['height']
        base_name, _ = os.path.splitext(item['file_name'])
        lbl_path = os.path.join(out_lbl_dir, f"{base_name}.txt")
        
        with open(lbl_path, 'w') as f:
            for ann in item['anns']:
                cls_id = ann['class_id']
                x_min, y_min, w, h = ann['bbox']
                
                x_c = (x_min + w / 2.0) / img_w
                y_c = (y_min + h / 2.0) / img_h
                w_n = w / img_w
                h_n = h / img_h
                
                x_c = max(0.0, min(1.0, x_c))
                y_c = max(0.0, min(1.0, y_c))
                w_n = max(0.0, min(1.0, w_n))
                h_n = max(0.0, min(1.0, h_n))
                
                f.write(f"{cls_id} {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}\n")
                
                run_stats['class_counts'][list(TARGET_CLASSES.keys())[cls_id]] += 1
                run_stats['total_annotations'] += 1

def main():
    args = setup_args()
    random.seed(args.seed)
    
    stats_accumulator = {
        'skipped_crowd': 0,
        'skipped_invalid_dim': 0,
        'skipped_small_area': 0
    }
    
    train_images = process_split('train', args.ann_train, args.images_train, args.max_train, args, stats_accumulator)
    val_images = process_split('val', args.ann_val, args.images_val, args.max_val, args, stats_accumulator)
    
    all_images = train_images + val_images
    
    run_stats = {
        'total_images': len(all_images),
        'train_images': len(train_images),
        'val_images': len(val_images),
        'total_annotations': 0,
        'class_counts': {k: 0 for k in TARGET_CLASSES.keys()},
        'skipped_crowd_boxes': stats_accumulator['skipped_crowd'],
        'skipped_invalid_dim_boxes': stats_accumulator['skipped_invalid_dim'],
        'skipped_small_area_boxes': stats_accumulator['skipped_small_area'],
    }
    
    print("\n--- Summary ---")
    print(f"Total Train images kept: {len(train_images)}")
    print(f"Total Val images kept: {len(val_images)}")
    print(f"Skipped crowd: {stats_accumulator['skipped_crowd']}")
    print(f"Skipped invalid dims: {stats_accumulator['skipped_invalid_dim']}")
    print(f"Skipped small areas (<{args.min_box_area}): {stats_accumulator['skipped_small_area']}")
    
    if not args.dry_run:
        os.makedirs(args.output_root, exist_ok=True)
        
        write_yolo_labels(train_images, 'train', run_stats, args)
        write_yolo_labels(val_images, 'val', run_stats, args)
        
        yaml_content = {
            'path': os.path.abspath(args.output_root),
            'train': 'images/train',
            'val': 'images/val',
            'names': {v: k for k, v in TARGET_CLASSES.items()}
        }
        with open(os.path.join(args.output_root, 'data.yaml'), 'w') as f:
            yaml.dump(yaml_content, f, sort_keys=False)
            
        with open(os.path.join(args.output_root, 'subset_stats.json'), 'w') as f:
            json.dump(run_stats, f, indent=4)
            
        with open(os.path.join(args.output_root, 'subset_images.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['split', 'img_id', 'file_name', 'score', 'num_annotations'])
            for img in all_images:
                writer.writerow([img['split'], img['img_id'], img['file_name'], img['score'], len(img['anns'])])
                
        print(f"Dataset successfully exported to {args.output_root}")
        print("Included files: data.yaml, subset_stats.json, subset_images.csv, images/, labels/")
    else:
        print("\n[Dry Run] Validated inputs and computed statistics. No files written.")

if __name__ == "__main__":
    main()
