"""
NanoDet COCO Coverage Estimation

Estimates how much of the VZ tag ecosystem can be covered by NanoDet's
80-class COCO vocabulary, weighted by real tag frequency.
"""

import csv
import re
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# COCO 80 class names (from nanodet-plus-m_320.yml)
# ---------------------------------------------------------------------------
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

# ---------------------------------------------------------------------------
# Tier 2 alias map — conservative, top-200 only
# ---------------------------------------------------------------------------
TOP200_COCO_ALIAS_MAP = {
    "Adult": "person",
    "Woman": "person",
    "Girl": "person",
    "Man": "person",
    "Child": "person",
    "Kid": "person",
    "Boy": "person",
    "Baby": "person",
    "Toddler": "person",

    "Lcd Screen": "tv",
    "Computer Monitor": "tv",
    "Monitor": "tv",

    "Mobile Phone": "cell phone",

    "Armchair": "chair",
    "Park Bench": "bench",

    "Remote Control": "remote",
}


def normalize(text: str) -> str:
    """Lowercase, strip, collapse whitespace, standardize punctuation."""
    t = text.lower().strip()
    t = re.sub(r"[-/\\]", " ", t)          # hyphens / slashes -> space
    t = re.sub(r"[^\w\s]", " ", t)         # other punctuation -> space
    t = re.sub(r"\s+", " ", t).strip()     # collapse spaces
    return t


def main():
    csv_path = Path(__file__).parent / "VZ_TAG_FREQUENCY.csv"

    # ------------------------------------------------------------------
    # 1. Load CSV
    # ------------------------------------------------------------------
    raw_rows = 0
    tag_freq_raw = defaultdict(int)

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_rows += 1
            tag = row["SIP_TAG"].strip()
            freq = int(row["TAG_FREQ"])
            tag_freq_raw[tag] += freq

    # ------------------------------------------------------------------
    # 2. Compute weights
    # ------------------------------------------------------------------
    total_freq = sum(tag_freq_raw.values())
    tag_weights = {tag: (freq / total_freq) * 100 for tag, freq in tag_freq_raw.items()}
    weight_sum = sum(tag_weights.values())

    # ------------------------------------------------------------------
    # 3. Header stats
    # ------------------------------------------------------------------
    print("=" * 60)
    print("COCO COVERAGE ESTIMATION")
    print("=" * 60)
    print(f"Mode:                        full-window aggregate")
    print(f"Raw CSV rows:                {raw_rows:,}")
    print(f"Unique tags after agg:       {len(tag_freq_raw):,}")
    print(f"Total aggregated tag freq:   {total_freq:,}")
    print(f"Weight sum check:            {weight_sum:.1f}")
    print()

    # ------------------------------------------------------------------
    # 4. Tier 1 — Normalized Exact Match
    # ------------------------------------------------------------------
    norm_coco = {normalize(c): c for c in COCO_CLASSES}

    tier1_matched_tags = {}      # vz_tag -> coco_class
    tier1_matched_coco = set()

    for tag in tag_freq_raw:
        ntag = normalize(tag)
        if ntag in norm_coco:
            tier1_matched_tags[tag] = norm_coco[ntag]
            tier1_matched_coco.add(norm_coco[ntag])

    tier1_weight = sum(tag_weights[t] for t in tier1_matched_tags)

    print("-" * 60)
    print("TIER 1 — Normalized Exact Match")
    print("-" * 60)
    print(f"Matched VZ tags:             {len(tier1_matched_tags)}")
    print(f"Matched COCO classes:        {len(tier1_matched_coco)} / {len(COCO_CLASSES)}")
    print(f"Covered weight:              {tier1_weight:.2f}%")
    print()

    # ------------------------------------------------------------------
    # 5. Tier 2 — Alias match for top 200 unmatched tags
    # ------------------------------------------------------------------
    sorted_tags = sorted(tag_freq_raw.keys(), key=lambda t: tag_freq_raw[t], reverse=True)
    top200 = sorted_tags[:200]

    # Tier 1 coverage within top 200
    tier1_top200_weight = sum(tag_weights[t] for t in top200 if t in tier1_matched_tags)

    # Build normalized alias lookup
    norm_alias = {normalize(k): v for k, v in TOP200_COCO_ALIAS_MAP.items()}

    tier2_matched_tags = {}
    for tag in top200:
        if tag in tier1_matched_tags:
            continue
        ntag = normalize(tag)
        if ntag in norm_alias:
            tier2_matched_tags[tag] = norm_alias[ntag]

    tier2_weight = sum(tag_weights[t] for t in tier2_matched_tags)
    final_weight = tier1_weight + tier2_weight

    print("-" * 60)
    print("TIER 2 — Alias Match (top 200 unmatched)")
    print("-" * 60)
    print(f"Tier 1 exact-covered mass (top 200): {tier1_top200_weight:.2f}%")
    print(f"Aliased tags:                {len(tier2_matched_tags)}")
    print(f"Additional covered weight:   {tier2_weight:.2f}%")
    print(f"Final covered weight (T1+T2):{final_weight:.2f}%")
    print()

    # ------------------------------------------------------------------
    # 6. Alias detail
    # ------------------------------------------------------------------
    print("-" * 60)
    print("TIER 2 ALIAS DETAIL")
    print("-" * 60)
    for tag in sorted(tier2_matched_tags, key=lambda t: tag_weights[t], reverse=True):
        coco = tier2_matched_tags[tag]
        print(f"  {tag:<25s} -> {coco:<15s}  (weight: {tag_weights[tag]:.2f}%)")
    print()

    # ------------------------------------------------------------------
    # 7. Optional note
    # ------------------------------------------------------------------
    print("-" * 60)
    print("NOTE")
    print("-" * 60)
    print("If looser mappings (Phone -> cell phone, Stool -> chair)")
    print("are added, coverage may rise slightly. These are excluded")
    print("by default to keep the estimate conservative.")
    print("=" * 60)


if __name__ == "__main__":
    main()
