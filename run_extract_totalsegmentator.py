"""
Launch full TotalSegmentator preprocessing:
  - All 50 organs (class 0=background, class 1..50=organs)
  - Volume-level normalization (consistent intensity scale)
  - PNG 128x128 (2D training) + NIfTI 256x256x32 (3D training)
  - Output: Test_Dataset_Final/TotalSegmentator/
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from qc4bias.ds_creation.extract_totalsegmentator import preprocess_totalsegmentator

ROOT_TS    = os.path.join(os.path.dirname(__file__), 'TotalsegmentatorMRI_dataset_v200')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'Test_Dataset_Final', 'TotalSegmentator')

df_2d, df_3d = preprocess_totalsegmentator(
    root_ts        = ROOT_TS,
    output_dir     = OUTPUT_DIR,
    img_size       = 256,
    nifti_size     = 256,
    depth_z        = 32,
    min_organ_pixels = 50,
    skip_existing  = True,
    family_filter  = 'dominant',
)

print(f"\ndf_2d:  {len(df_2d):,} rows  → {OUTPUT_DIR}/df_totalsegmentator.csv")
print(f"df_3d:  {len(df_3d):,} rows  → {OUTPUT_DIR}/df_totalsegmentator_3d.csv")
