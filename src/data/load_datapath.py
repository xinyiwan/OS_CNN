import os

import pandas as pd


LABELS_CSV = '/projects/prjs1779/Osteosarcoma/clinical_features/clinical_features_factorized.csv'

# STIR segmentations removed from the T2W_FS group (same list as OS_WORC's
# src/exp/excluded_T2W_FS_STIR.csv). Rows are matched on their folder name,
# e.g. OS_000014_02.
EXCLUDED_T2W_FS_STIR_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        'excluded_T2W_FS_STIR.csv')


def load_excluded_segmentations(csv_path=EXCLUDED_T2W_FS_STIR_CSV):
    """Set of segmentation folder names to exclude from T2W_FS."""
    excluded = pd.read_csv(csv_path)['segmentation'].str.strip()
    return set(excluded)


def _path_folders(path):
    return set(os.path.normpath(str(path)).split(os.sep))


def load_os_by_modality_version(modality, version, return_subjects=False, exclude_stir=True):
    """
    Load data with optional subject information
    
    Parameters:
    - modality: imaging modality
    - version: segmentation version
    - return_subjects: if True, also return subject IDs
    
    Returns:
    - image_files, segmentation_files, labels, (optional: subject_ids)
    """
    
    # Load dataframes
    df_path = f'/projects/prjs1779/Osteosarcoma/preprocessing/{modality}_df.csv'
    df = pd.read_csv(df_path)

    # replace path for snail
    # If you know which columns contain file paths
    path_columns = ['image_path', 'seg_v0_path', 'seg_v1_path', 'seg_v9_path'] 
    for col in path_columns:
        if col in df.columns:
            df[col] = df[col].str.replace('/exports/lkeb-hpc-data/XnatOsteosarcoma/', '/projects/prjs1779/')
            df[col] = df[col].str.replace('/exports/lkeb-hpc/xwan/osteosarcoma/', '/projects/prjs1779/os_data_tmp/os_data_tmp/')

    labels_df = pd.read_csv(LABELS_CSV)
    
    # Filter included images
    df = df[df['included'] == 'yes']
    
    # Get segmentation column
    seg_column = f'seg_{version}_path'
    
    if seg_column not in df.columns:
        available_columns = [col for col in df.columns if 'seg_v' in col]
        raise ValueError(f"Segmentation version {version} not found. Available versions: {available_columns}")
    
    # Create label mapping
    label_mapping = dict(zip(labels_df['Patient'], labels_df.iloc[:, -1]))

    # STIR exclusion for T2W_FS: drop the listed segmentations (per image, so a
    # subject keeps any other T2W_FS image).
    excluded = set()
    if exclude_stir and modality == 'T2W_FS':
        excluded = load_excluded_segmentations()
        present = set()
        keep = []
        for _, row in df.iterrows():
            folders = _path_folders(row['image_path']) | _path_folders(row[seg_column])
            hit = folders & excluded
            present |= hit
            keep.append(not hit)
        df = df[keep]
        missing = sorted(excluded - present)
        if missing:
            print(f"Warning: excluded STIR segmentations not found in {modality}_df.csv: {missing}")
        print(f"STIR exclusion: removed {len(excluded) - len(missing)} of {len(excluded)} listed segmentations")

    # Prepare lists
    image_files = []
    segmentation_files = []
    labels = []
    subject_ids = []

    for idx, row in df.iterrows():
        subject_id = row['Subject']
        # add a 0 after OS_
        subject_id_t = subject_id.replace('OS_0', 'OS_00')

        if subject_id_t in label_mapping:
            image_files.append(row['image_path'])
            segmentation_files.append(row[seg_column])
            labels.append(label_mapping[subject_id_t])
            subject_ids.append(subject_id)
        else:
            print(f"Warning: Subject {subject_id} not found in labels CSV, skipping...")
    
    print(f"Loaded {len(image_files)} images for {modality} {version}")
    print(f"Subjects: {len(set(subject_ids))}, Images: {len(image_files)}")
    print(f"Label distribution: {pd.Series(labels).value_counts().sort_index().to_dict()}")
    
    if return_subjects:
        return image_files, segmentation_files, labels, subject_ids
    else:
        return image_files, segmentation_files, labels

if __name__ == "__main__":
    # Basic usage
    # image_files, segmentation_files, labels = load_os_by_modality_version('T1W', 'v0')
    
    # With subject information
    image_files, segmentation_files, labels, subjects = load_os_by_modality_version('T1W', 'v0', return_subjects=True)
    
    # Print some statistics
    print(f"\nFirst 5 image files: {image_files[:5]}")
    print(f"First 5 segmentation files: {segmentation_files[:5]}")
    print(f"First 5 labels: {labels[:5]}")
    print(f"First 5 subjects: {subjects[:5]}")
