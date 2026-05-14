#!/usr/bin/env python3
"""
Measure MFI in 3D Inside Mask (Batch)
======================================
Processes multi-channel 3D TIFF stacks (Z, Y, X, C) to segment cells
using actin + nucleus channels, then measures mean fluorescence
intensity (MFI) of antigen and DQ-OVA inside each cell.

Usage:
    python measure_mfi_batch.py /path/to/image/directory/

Assumes TIFF files with 4 channels in this order:
    0: Actin (segmentation)
    1: Antigen (MFI measurement)
    2: DQ-OVA (MFI measurement)
    3: Nucleus (segmentation helper)
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

from skimage import io, filters, measure, morphology
import scipy.ndimage as ndi


# ---------------------------------------------------------------------------
# Configurable parameters
# ---------------------------------------------------------------------------
VOXEL_Z = 0.18        # z-step in µm
VOXEL_XY = 0.035      # xy pixel size in µm
MIN_CELL_VOLUME = 500 # minimum object volume in voxels
NUC_DILATION = 15     # iterations to dilate nucleus mask
ACTIN_THRESHOLD_FACTOR = 0.8  # scale Otsu threshold for actin

# Channel indices (adjust if your data uses a different order)
CH_ACTIN = 0
CH_ANTIGEN = 1
CH_DQOVA = 2
CH_NUCLEUS = 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _normalise(c):
    """Min-max normalise a single channel to [0, 1]."""
    cmin, cmax = np.min(c), np.max(c)
    if cmax - cmin < 1e-12:
        return np.zeros_like(c)
    return (c - cmin) / (cmax - cmin)


# ---------------------------------------------------------------------------
# Segmentation pipeline
# ---------------------------------------------------------------------------
def segment_cell(channel_actin, channel_nucleus):
    """
    Return a binary mask of the *single largest* cell object.

    Pipeline
    --------
    1. Otsu threshold of blurred nucleus → dilate to catch cytoplasm.
    2. Slice-by-slice Otsu threshold of actin (rescued by factor).
    3. Union of actin + dilated nucleus.
    4. 2D closing (dilate → fill holes → erode) to plug gaps per slice.
    5. Remove small objects, label, keep only the largest connected
       component.
    """
    # 1. Nucleus mask
    nuc_blurred = filters.gaussian(channel_nucleus, sigma=1)
    nuc_mask = nuc_blurred > filters.threshold_otsu(nuc_blurred)
    nuc_mask = ndi.binary_dilation(nuc_mask, iterations=NUC_DILATION)

    # 2. Slice-by-slice actin mask
    actin_norm = _normalise(channel_actin)
    actin_mask = np.zeros_like(actin_norm, dtype=bool)
    for i in range(actin_norm.shape[0]):
        slice_ = actin_norm[i]
        if slice_.max() > 0.1:                     # skip empty slices
            thresh = filters.threshold_otsu(slice_) * ACTIN_THRESHOLD_FACTOR
            actin_mask[i] = slice_ > thresh

    # 3. Merge
    combined = actin_mask | nuc_mask

    # 4. 2D morphological closing per slice
    filled = np.zeros_like(combined, dtype=bool)
    for i in range(combined.shape[0]):
        temp = ndi.binary_dilation(combined[i], iterations=10)
        temp = ndi.binary_fill_holes(temp)
        filled[i] = ndi.binary_erosion(temp, iterations=10)

    # 5. Clean + keep largest object
    cleaned = morphology.remove_small_objects(filled, min_size=MIN_CELL_VOLUME)
    labels = measure.label(cleaned, connectivity=3)

    if labels.max() == 0:
        return None  # no object found

    # Measure areas and keep the largest label
    props = measure.regionprops_table(labels, properties=('label', 'area'))
    largest_label = pd.DataFrame(props).sort_values('area', ascending=False).iloc[0]['label']
    return labels == largest_label


# ---------------------------------------------------------------------------
# Per-image processing
# ---------------------------------------------------------------------------
def process_image(filepath, voxel_volume):
    """
    Load a 4-channel TIFF, segment, and return a dict of MFI measurements.

    Returns None if segmentation fails.
    """
    print(f"  Processing: {os.path.basename(filepath)}")
    img = io.imread(filepath)                     # expected shape (Z, Y, X, C)

    ch_actin  = img[..., CH_ACTIN]
    ch_antigen = img[..., CH_ANTIGEN]
    ch_dqova  = img[..., CH_DQOVA]
    ch_nuc    = img[..., CH_NUCLEUS]

    cell_mask = segment_cell(ch_actin, ch_nuc)
    if cell_mask is None:
        print("    → No cells found.")
        return None

    # MFI inside mask
    mfi_antigen = np.mean(ch_antigen[cell_mask])
    mfi_dqova   = np.mean(ch_dqova[cell_mask])
    voxels      = np.count_nonzero(cell_mask)

    return {
        'filename':    os.path.basename(filepath),
        'voxels':      voxels,
        'volume_um3':  voxels * voxel_volume,
        'mfi_antigen': mfi_antigen,
        'mfi_dqova':   mfi_dqova,
        'bg_antigen':  float(np.mean(ch_antigen)),   # whole-image mean
        'bg_dqova':    float(np.mean(ch_dqova)),
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Segment 3D cells from TIFF stacks and measure MFI.")
    parser.add_argument(
        'image_dir',
        help="Directory containing .tif files (or glob pattern).")
    parser.add_argument(
        '-o', '--output', default=None,
        help="Output CSV path (default: <image_dir>/Analysis_Summary.csv).")
    args = parser.parse_args()

    image_dir = args.image_dir
    output_csv = args.output or os.path.join(image_dir, "Analysis_Summary.csv")

    # Resolve file list
    files = sorted(glob.glob(os.path.join(image_dir, '*.tif')))
    if not files:
        print(f"No .tif files found in '{image_dir}'.")
        sys.exit(1)

    voxel_volume = VOXEL_Z * VOXEL_XY * VOXEL_XY

    results = []
    for f in files:
        row = process_image(f, voxel_volume)
        if row is not None:
            results.append(row)

    if not results:
        print("No cells were segmented in any image.")
        sys.exit(1)

    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"\n✅ Saved {len(df)} cells to {output_csv}")


if __name__ == "__main__":
    main()
