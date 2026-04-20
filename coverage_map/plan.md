# NanoDet COCO Coverage Estimation Spec

## Goal
Estimate how much of the existing VZ tag ecosystem can be covered by NanoDet’s **80-class COCO vocabulary**, with the main focus on **weighted coverage** based on real tag frequency.

The key metric is:

> **What percentage of total tag-frequency mass can be covered by NanoDet’s 80 COCO classes?**

---

## Input

Expected input columns from VZ_TAG_FREQUENCY.csv

- `EVENT_DATE`
- `SIP_TAG`
- `TAG_FREQ`

Assumption for this run:

- **Aggregate across the full uploaded window**
- Then rank tags by total aggregated frequency

---

## Aggregation Logic

1. Aggregate duplicate rows by `SIP_TAG`
2. Compute:
   - `tag_freq_agg = sum(TAG_FREQ)`
   - `tag_weight = tag_freq_agg / total_tag_freq * 100`
3. Verify:
   - `sum(tag_weight)` is approximately `100`

---

## Current Dataset Snapshot

Using full-window aggregate:

- **Date range:** `2026-03-31` to `2026-04-07`
- **Unique tags after aggregation:** `3,637`
- **Total aggregated tag frequency:** `4,511,762,188`
- **Weight sum check:** `100.0`
- **Top 200 tags account for:** `65.74%` of all tag mass

---

## Matching Strategy

Use **two tiers only**.

### Tier 1 — Safe Normalized Exact Match
Apply the following normalization to both VZ tags and COCO labels:

- lowercase
- trim spaces
- collapse repeated spaces
- standardize punctuation / hyphens / slashes into spaces

Do **not** use fuzzy matching.

Examples:

- `Dining Table` -> `dining table`
- `Cell Phone` -> `cell phone`

### Tier 2 — Alias Match for Top 200 Unmatched Tags Only
After Tier 1:

- take only the **top 200 tags by frequency**
- among those, only inspect the **unmatched** ones
- apply a small curated alias map

Rules:

- do **not** alias outside top 200
- do **not** map generic concepts just to inflate coverage
- do **not** use fuzzy or semantic guesswork beyond the curated map

---

## Metrics to Print

Keep output simple.

### Header Stats
Print:

- chosen mode
- number of raw rows
- number of unique tags after aggregation
- total aggregated tag frequency
- weight sum check

### Tier 1 Stats
Print:

- number of matched VZ tags
- number of matched COCO classes
- covered weight %

Current estimate for this file:

- **matched COCO classes:** `74 / 80`
- **covered weight:** `9.40%`

Within the **top 200 tags only**:

- **Tier 1 exact-covered mass:** `7.73%`

### Tier 2 Stats
Print:

- number of top-200 unmatched tags that were aliased
- additional covered weight from aliasing
- final covered weight after Tier 1 + Tier 2

Current conservative estimate:

- **additional covered weight from Tier 2:** `11.29 percentage points`
- **final covered weight:** `20.69%`

Optional note:

- if looser mappings like `Phone -> cell phone` and `Stool -> chair` are added, coverage may rise to about `21.40%`
- keep those optional, not default

---

## Tier 2 Alias Map

Use this conservative map:

```python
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

    "Remote Control": "remote"
}