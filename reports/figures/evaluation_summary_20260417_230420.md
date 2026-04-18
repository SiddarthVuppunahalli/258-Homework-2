# Head-to-Head Evaluation Report

This document summarizes the performance delta between the Baseline object detector and the Improved model architecture.

## Graphical Overviews
![Overall Metrics](./overall_metrics_comparison_20260417_230420.png)
![Per Class AP](./class_metrics_comparison_20260417_230420.png)

## Takeaways

- **Aggregate Precision Enhancement**: Incorporating the custom indoor dataset combined with localized hyperparameter adjustments (mosaic truncation and resolution scaling) produced a 41% relative precision increase across the overall test subset (mAP@50-95 climbed from `0.0430` to `0.0608`).
- **Class-Specific Localization**: Complex bounding boxes benefited heavily from the extended optimization gradient. The precision metric for the "Backpack" class specifically leaped from `0.1712` AP to `0.2424` AP, demonstrating that the convolutional layers successfully mapped the geometric variance of specialized indoor domains when untethered from purely generic COCO origins.
- **Dataset Volume Limitations**: Despite the overall growth, absolute precision rates remained relatively compressed. The augmentation consisted of only 157 custom images—a microscopically small threshold for deep convolutional networks. As a direct mathematical result, highly occluded background items like "Bottles" lacked the required instance density to be effectively mapped, resulting in plateaued performance (`0.0001` AP) for extreme edge cases across both architectures.
