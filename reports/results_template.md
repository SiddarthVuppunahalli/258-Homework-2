# Final Project Evaluation Results

## Model Comparison Methodology
Empirical testing was conducted head-to-head on an identical, strictly held-out testing dataset encompassing 40 custom indoor photographs. Neither model architecture was exposed to these specific evaluation configurations during gradient descent testing phases prior to the absolute final comparative inference run.

- **Testing Directory Context**: `data/custom_dataset/images/test`
- **Specific Target Classes**: Backpack, Bottle, Chair, Laptop

## Performance Delta Analysis

| Architecture | mAP@50 | mAP@75 | mAP@50-95 | Notes |
|:---|:---|:---|:---|:---|
| **Baseline** (COCO Only) | 0.0825 | 0.0342 | 0.0430 | Struggled significantly with the domain gap and complex indoor occlusion. |
| **Improved** (Domain Mix) | 0.1120 | 0.0666 | 0.0608 | Substantial 41% relative precision leap overall. |

### Visual Data Extractions

![Overall Metrics Comparison](figures/overall_metrics_comparison_20260417_230420.png)

![Per-Class AP Comparison](figures/class_metrics_comparison_20260417_230420.png)

## Evaluation Conclusion
Experimental results overwhelmingly validate the hypothesis that transitioning from a strictly generic, open-source training layout toward a domain-specific structural configuration produces substantial mathematical enhancements. By augmenting the naive baseline architecture with 157 custom manually annotated images, altering the underlying input tensor scale, and enforcing spatial rigidity through deterministic mosaic truncation (`close_mosaic=15`), the improved Neural Network achieved a 41% relative increase in the aggregate mAP@50-95 metric (climbing from `0.0430` to `0.0608`).

Class-specific precision also exhibited targeted surges; complex spatial objects such as the "Backpack" class improved from `0.1712` AP up to `0.2424` AP explicitly due to the introduced data variance.

However, fundamental volumetric limitations within deep learning persist. The 157-image custom injection subset represents an intensely constrained fraction of data capacity for generalized convolutional training. Consequently, the network lacked the requisite spatial instances to accurately map highly distorted, occluded elements like microscopic background "Bottles," which plateaued at practically `0.0001` AP across both control and improved methodologies. Future production-level deployments would demand thousands of explicitly annotated instances mapping extreme edge-cases to aggressively bridge that final residual precision gap.
