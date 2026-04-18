# 2D Object Detection Training Optimization

Course project focused on optimizing a 2D object detector using Ultralytics YOLO11 for specific indoor classes.

## Classes
- backpack
- bottle
- chair
- laptop

## Workflow
1. **Data Prep**: Route COCO subset and build custom split.
2. **Train Baseline**: Train on COCO subset only.
3. **Train Improved**: Train on COCO subset + custom dataset train split.
4. **Evaluate**: Compare both models on the held-out custom test set.

## Requirements
To build the COCO subsets, `pycocotools` is required. Note that on Windows you may need the C++ build tools, or you can install a precompiled binary:
```bash
pip install pycocotools
# OR for Windows if you run into build errors:
pip install pycocotools-windows
```

## Execution
Use the scripts in `scripts/` to run through the project pipeline.

Example command for generating the custom COCO subset:
```bash
python scripts/build_coco_indoor_subset.py \
    --ann-train data/annotations/instances_train2017.json \
    --ann-val data/annotations/instances_val2017.json \
    --images-train data/train2017 \
    --images-val data/val2017 \
    --output-root data/processed/coco_indoor_4cls \
    --indoor-bias \
    --min-box-area 100 \
    --max-chair-only 150 \
    --max-bottle-only 150 \
    --max-train 722 \
    --max-val 128
```

Detailed steps and parameters can be found inside each script using `--help`.
Example dataset validation:
```bash
python scripts/validate_yolo_dataset.py \
    --dataset-root data/processed/coco_indoor_4cls \
    --splits train val \
    --allow-empty-labels
```

Example dataset merging:
```bash
python scripts/merge_datasets.py \
    --coco-root data/processed/coco_indoor_4cls \
    --custom-root data/custom_dataset \
    --output-root data/processed/merged_trainval \
    --val-source custom \
    --mode copy
```

## Training

### Baseline Model
To optimally execute the baseline training on local hardware:
```bash
python scripts/train_baseline.py \
    --data data/processed/coco_indoor_4cls/data.yaml \
    --epochs 50 \
    --imgsz 640 \
    --batch 16 \
    --device 0
```

To run identically on limited Kaggle/Colab resources, rely on AutoBatch (`--batch -1`):
```bash
python scripts/train_baseline.py \
    --data data/processed/coco_indoor_4cls/data.yaml \
    --epochs 50 \
    --imgsz 640 \
    --batch -1
```

### Improved Model
Once the baseline finishes, you can evaluate the mathematically-merged architecture identically:
```bash
python scripts/train_improved.py \
    --data data/processed/merged_trainval/data.yaml \
    --epochs 100 \
    --imgsz 800 \
    --batch -1
```

## Evaluation & Metrics Output
To run your final test-set comparisons and generate the academic plots, ensure both training runs are complete, then execute the evaluation suite:

**1. Run Evaluation on the local Test split:**
```bash
python scripts/evaluate_compare.py \
    --baseline outputs/baseline/run/weights/best.pt \
    --improved outputs/improved/run/weights/best.pt \
    --test-root data/custom_dataset \
    --output-dir outputs/comparisons
```
*(Note: If you run this on Kaggle, remember to update the paths strictly to `/kaggle/working...` like you did during training).*

**2. Generate Comparison Graphs:**
Look in `outputs/comparisons` for your newly generated JSON file, then run:
```bash
python scripts/export_results.py --eval-json outputs/comparisons/evaluation_YOUR_TIMESTAMP.json
```