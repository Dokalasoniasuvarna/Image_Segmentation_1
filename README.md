# Can Post-Training Decision Rules Repair Rare-Class Errors in Five-Class Semantic Segmentation?

**Author:** Sonia Suvarna Dokala (24085938)  
**Module:** Research Methods in Data Science (7PAM2015), Assignment 2  
**Notebook:** `Sonia-decision-rules.ipynb`

## Experimental arms

One `ConvNeXt-Tiny` encoder with an all-MLP decoder (`side = 352`) is trained per seed (`3801, 3802, 3803, 3804, 3805`) under plain unweighted cross-entropy loss (`ignore_index = 255` for crowd regions and evaluation padding), using rarest-class crop anchoring and `6x` clock-image repeats (sampling only, no loss weights). Four decision rules are compared on the exact same saved `float16` original-resolution logits:

| Rule | Post-training decision rule | Parameters tuned on validation only |
| --- | --- | --- |
| A | Plain per-pixel arg-max | None |
| B | Logit adjustment (`logits - tau * log(pi_c)`, Menon et al., 2021) | Scalar `tau` from printed grid |
| C | Iterative 8-connected component area filter (pixels in sub-threshold components advance a per-pixel rank pointer to the next-most-probable class until none remain) | Four per-class `min_area[c]` thresholds (original pixels) |
| D | Rule B followed by Rule C | `tau` from B plus four per-class `min_area[c]` on adjusted logits |

Explicit training stabilisers: gradient norm clipping at `1.0`, two-rate `AdamW` (`enc_lr = 1e-4`, `dec_lr = 1e-3`, weight decay `0.05` excluded from normalisation weights and biases), linear warm-up (`8%`) with per-update cosine decay, and automatic mixed precision (`fp16`) during CUDA training forward passes while cross-entropy loss is always computed on `float32` logits and all scoring and inference run in `float32`.

## Data placement

Place the following files in the Colab working directory (`/content`) or the local working directory before running:

1. `RMDS_segmentation_dataset_semA_2026.zip` (or the extracted `RMDS_segmentation_dataset_semA_2026/` folder containing `annotations.json` and `images/`).
2. `Gemini-images.zip` (or a `gemini/` folder containing `01.png` to `10.png` and `prompts.txt`). If omitted at startup, Section O prints a clear skip message and the notebook still completes packaging.

## Colab setup

1. Open `Sonia-decision-rules.ipynb` in Google Colab.
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Upload `RMDS_segmentation_dataset_semA_2026.zip` and `Gemini-images.zip` to `/content` (or upload when Section B prompts).
4. Leave `START_FRESH = True` in Section A for a clean run (set to `False` only to resume after a disconnect in the same session).
5. Click **Runtime > Run all**.
6. Keep the downloaded `sonia_decision.zip` and save the executed notebook (`File > Download > .ipynb`).

## Run order

| Section | Purpose |
| --- | --- |
| A | Environment setup, INI configuration (`configparser` + `SD_` overrides), static namespaces `Data`, `Net`, `Judge` |
| B | Locate dataset archive and Gemini images at startup |
| C | Audit 24 source categories, decode polygons/RLE, resolve overlaps, map crowd pixels to ignore (255) |
| D | Thumbnail 16-bin colour-histogram intersection and MSE near-duplicate screen |
| E | Stratified 70/15/15 split search (200 candidates, seed 3890) balancing presence and clock pixel mass |
| F | Training-split EDA: class priors, co-occurrence, aspect ratios, connected-component area distributions |
| G | Training sampler (rarest-class crop anchoring, clock repeats), batch visual check, hand-worked metric check |
| H | `ConvNeXt-Tiny` + all-MLP decoder parameter count and warmed-up timing pilot against 115-minute budget |
| I | Five-seed unweighted cross-entropy training, non-finite abort guard, validation clock pixel counts, learning curves |
| J | Validation tuning of `tau` and `min_area[c]`, two-fold cross-fit optimism gap, rule selection |
| K | Held-out test evaluation of Rules A, B, C, D at original resolution; per-class IoU, Dice, precision, recall |
| L | Paired image-level bootstrap (2000 reps), hypothesis checks, ECE reliability table, component sizes, most-changed gallery |
| M | Pretrained ADE20K comparator (`openmmlab/upernet-swin-tiny`, fallback `nvidia/segformer-b2-finetuned-ade-512-512`) |
| N | Full-precision checkpoint reload check (pixel-by-pixel against in-memory logits) and arbitrary-image segmenter check |
| O | Qualitative evaluation of ten unseen Gemini images under Rules A, B, C, and D |
| P | Keep checkpoints and logit caches on disk for resume, write provenance, and zip `sonia_decision.zip` (deployed checkpoint only) |

## How long it takes

The reported run used a Colab Tesla T4 GPU. The Section H timing pilot projected 90.0 minutes in total (training 23.8, validation passes 6.1, Section J tuning 56.1, other 4.0) against the 115 minute budget. The run itself took 59.85 minutes from start to packaging. The five seeds summed to 38.44 minutes of training (7.64 to 7.80 minutes each, with the validation pass after every epoch included), and Section J took 14.43 minutes, well under its projection. All five seeds completed and none aborted.

## What the run writes

Inside `sonia_decision/` (packed into `sonia_decision.zip`):
- `checkpoints/model_s<seed>.pt`: deployed full-precision (`float32`) checkpoint only.
- `metrics/`: `split_manifest.json`, `history_s<seed>.json`, `val_cm_<rule>_s<seed>.npz`, `test_cm_<rule>_s<seed>.npz`, `comparator_test_cm.npz`.
- `figures/`: PNG figures from Sections C, D, F, G, I, K, L, N, and O.
- `gemini_labels/`: original-resolution class-ID PNG label maps for all ten Gemini images under Rules A, B, C, and D.
- `gemini_overlays/`: blended overlay PNGs for the selected rule.
- `provenance.txt`: hashes, seed counts, selected rule, and runtime summary.

## Segmenting a new unlabelled image

After loading the deployed checkpoint (`DEP_NET`) and frozen `DEP_PARAMS` (note that `segment_unlabelled_image` uses the supplied `DEP_PARAMS` directly and does not apply the resolution-based Gemini area scaling used in Section O):

```python
pred_mask, overlay_rgb = Judge.segment_unlabelled_image(
    DEP_NET,
    pathlib.Path("my_photo.jpg"),
    SEL_RULE,
    LOG_PI,
    DEP_PARAMS,
    CFG["side"],
    pathlib.Path("my_photo_label.png"),
    pathlib.Path("my_photo_overlay.png"),
)
```

## Reproducibility

Random seeds (`split_seed = 3890`, training seeds `3801` to `3805`, `boot_seed = 3899`) are fixed in `INI_SPEC`, and every cached run is keyed on a joint SHA-256 hash of `CFG` and `split_manifest.json`. Configuration values can be overridden via `SD_` environment variables (for example `SD_EPOCHS`, `SD_SEEDS`, `SD_WORKERS`, `SD_MAX_STEPS_PER_EPOCH`) without editing notebook code.
