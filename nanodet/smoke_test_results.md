# NanoDet-m Smoke Test Results

## Run Info
- **Model:** NanoDet-m (ShuffleNetV2 1.0x, 320x320, 0.95M params, 0.72 GFLOPs)
- **Config:** `third_party/nanodet/config/legacy_v0.x_configs/nanodet-m.yml`
- **Checkpoint:** `nanodet_m.ckpt` (COCO pretrained)
- **Device:** CPU
- **Image set:** `data/visual_genome/resized_224_x_224/` (top 50 images, 1.jpg – 50.jpg)
- **Score threshold:** 0.35

## Summary
| Metric | Value |
|---|---|
| Images processed | 50 |
| Images with detections | 50 (100%) |
| Total detections | 298 |
| Avg detections per image | 5.96 |
| Avg inference time (CPU) | ~0.130s |

## Observations
- All 50 images produced at least 1 detection — no silent failures.
- Common COCO classes detected: person, car, tv, chair, keyboard, bottle, etc.
- Bounding boxes look reasonable on spot-checked visualizations.
- Inference is fast even on CPU (~130ms per 224x224 image).
- Images are 224x224 (smaller than the model's 320x320 input) — model still performs well.

## Verdict
NanoDet-m runs locally, produces sensible detections on Visual Genome images,
and is fast enough to be a viable edge detector candidate. Worth deeper evaluation.

## Next Steps
- Compare against other edge detectors (YOLO-NAS, PicoDet, etc.)
- Test on more diverse / harder images
- Benchmark latency on target edge hardware
