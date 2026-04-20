"""
NanoDet inference runner.

Usage:
    python run_inference.py --run-id 1 --image-dir ../data/visual_genome/full_res_subset
    python run_inference.py --run-id 2 --image-dir ../data/visual_genome/resized_224_x_224 --num-images 50
    python run_inference.py --run-id 3 --score-threshold 0.25
"""

import argparse
import csv
import json
import os
import sys
import time

import cv2
import torch

# ── Repo paths ───────────────────────────────────────────────────────────
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NANODET_ROOT = os.path.join(REPO_ROOT, "third_party", "nanodet")
sys.path.insert(0, NANODET_ROOT)

from nanodet.data.batch_process import stack_batch_img
from nanodet.data.collate import naive_collate
from nanodet.data.transform import Pipeline
from nanodet.model.arch import build_model
from nanodet.util import Logger, cfg, load_config, load_model_weight

# ── Defaults ─────────────────────────────────────────────────────────────
DEFAULT_CONFIG = os.path.join(
    NANODET_ROOT, "config", "legacy_v0.x_configs", "nanodet-m.yml"
)
DEFAULT_CHECKPOINT = os.path.join(REPO_ROOT, "nanodet_m.ckpt")
DEFAULT_IMAGE_DIR = os.path.join(
    REPO_ROOT, "data", "visual_genome", "full_res_subset"
)
DEFAULT_OUTPUT_ROOT = os.path.join(REPO_ROOT, "outputs", "nanodet")


# ── CLI ──────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="NanoDet inference runner")
    p.add_argument("--run-id", type=int, required=True,
                   help="Run number — outputs land in outputs/nanodet/RUN#<id>/")
    p.add_argument("--image-dir", default=DEFAULT_IMAGE_DIR,
                   help="Directory of input images")
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help="NanoDet YAML config path")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                   help="Model checkpoint path")
    p.add_argument("--num-images", type=int, default=None,
                   help="Max images to process (default: all in image-dir)")
    p.add_argument("--score-threshold", type=float, default=0.35,
                   help="Detection confidence threshold")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda:0"],
                   help="Inference device")
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT,
                   help="Root output directory")
    return p.parse_args()


# ── Predictor ────────────────────────────────────────────────────────────
class Predictor:
    def __init__(self, cfg, model_path, device="cpu"):
        logger = Logger(0, use_tensorboard=False)
        model = build_model(cfg.model)
        ckpt = torch.load(model_path, map_location="cpu")
        load_model_weight(model, ckpt, logger)
        self.model = model.to(device).eval()
        self.pipeline = Pipeline(cfg.data.val.pipeline, cfg.data.val.keep_ratio)
        self.cfg = cfg
        self.device = device

    def inference(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        img_info = {
            "id": 0,
            "file_name": os.path.basename(img_path),
            "height": img.shape[0],
            "width": img.shape[1],
        }
        meta = dict(img_info=img_info, raw_img=img, img=img)
        meta = self.pipeline(None, meta, self.cfg.data.val.input_size)
        meta["img"] = torch.from_numpy(meta["img"].transpose(2, 0, 1)).to(self.device)
        meta = naive_collate([meta])
        meta["img"] = stack_batch_img(meta["img"], divisible=32)
        with torch.no_grad():
            results = self.model.inference(meta)
        return meta, results

    def visualize(self, dets, meta, class_names, score_thres):
        return self.model.head.show_result(
            meta["raw_img"][0], dets, class_names,
            score_thres=score_thres, show=False,
        )


# ── Helpers ──────────────────────────────────────────────────────────────
def collect_images(image_dir, num_images=None):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [f for f in os.listdir(image_dir)
             if os.path.splitext(f)[1].lower() in exts]
    files.sort(key=lambda f: int(os.path.splitext(f)[0]))
    if num_images is not None:
        files = files[:num_images]
    return files


def extract_detections(dets, class_names, score_threshold):
    detected = []
    for class_id, bboxes in dets.items():
        for bbox in bboxes:
            score = float(bbox[-1])
            if score > score_threshold:
                x0, y0, x1, y1 = (float(v) for v in bbox[:4])
                detected.append({
                    "class": class_names[class_id],
                    "score": round(score, 3),
                    "bbox": [round(x0, 1), round(y0, 1),
                             round(x1, 1), round(y1, 1)],
                })
    detected.sort(key=lambda d: d["score"], reverse=True)
    return detected


def run_dir(output_root, run_id):
    return os.path.join(output_root, f"RUN#{run_id}")


# ── Main ─────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Resolve output paths
    run_root = run_dir(args.output_root, args.run_id)
    vis_dir = os.path.join(run_root, "visualizations")
    csv_path = os.path.join(run_root, "detections.csv")
    meta_path = os.path.join(run_root, "run_meta.json")

    if os.path.exists(run_root):
        print(f"ERROR: {run_root} already exists. Pick a new --run-id.")
        sys.exit(1)

    os.makedirs(vis_dir)

    # Load config & model
    load_config(cfg, args.config)
    print(f"Loading model from {args.checkpoint} ...")
    predictor = Predictor(cfg, args.checkpoint, device=args.device)
    print("Model loaded.\n")

    # Collect images
    images = collect_images(args.image_dir, args.num_images)
    total = len(images)
    print(f"Running inference on {total} images from {args.image_dir}\n")

    # Save run metadata
    run_meta = {
        "run_id": args.run_id,
        "model": "NanoDet-m",
        "config": os.path.basename(args.config),
        "checkpoint": os.path.basename(args.checkpoint),
        "device": args.device,
        "image_dir": args.image_dir,
        "num_images": total,
        "score_threshold": args.score_threshold,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    # Inference loop
    csv_rows = []
    width = len(str(total))

    for idx, fname in enumerate(images, 1):
        img_path = os.path.join(args.image_dir, fname)
        t0 = time.time()
        meta, res = predictor.inference(img_path)
        elapsed = time.time() - t0
        dets = res[0]

        detected = extract_detections(dets, cfg.class_names, args.score_threshold)
        labels = [d["class"] for d in detected]

        # Save visualization
        vis_img = predictor.visualize(dets, meta, cfg.class_names, args.score_threshold)
        cv2.imwrite(os.path.join(vis_dir, fname), vis_img)

        csv_rows.append({
            "file": fname,
            "num_detections": len(detected),
            "objects_detected": "; ".join(labels) if labels else "",
            "inference_time_s": round(elapsed, 4),
        })

        if idx % 10 == 0 or idx == total or idx <= 3:
            print(
                f"[{idx:>{width}}/{total}] {fname:>12s}  "
                f"{len(detected):2d} obj  {elapsed:.3f}s  "
                f"{', '.join(labels[:5]) or '(none)'}"
                f"{'...' if len(labels) > 5 else ''}"
            )

    # Write CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file", "num_detections", "objects_detected", "inference_time_s"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    # Summary
    total_dets = sum(r["num_detections"] for r in csv_rows)
    imgs_with_dets = sum(1 for r in csv_rows if r["num_detections"] > 0)
    avg_time = sum(r["inference_time_s"] for r in csv_rows) / len(csv_rows)

    summary = (
        f"\n── RUN#{args.run_id} Summary ──\n"
        f"Images processed:       {len(csv_rows)}\n"
        f"Images with detections: {imgs_with_dets}\n"
        f"Total detections:       {total_dets}\n"
        f"Avg inference time:     {avg_time:.3f}s\n"
        f"Output:                 {run_root}\n"
    )
    print(summary)

    # Append summary to run metadata
    run_meta["results"] = {
        "images_processed": len(csv_rows),
        "images_with_detections": imgs_with_dets,
        "total_detections": total_dets,
        "avg_inference_time_s": round(avg_time, 4),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)


if __name__ == "__main__":
    main()
