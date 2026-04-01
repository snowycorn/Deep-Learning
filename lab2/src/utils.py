import numpy as np

def mask_to_rle(mask: np.ndarray) -> str:
    """
    Encode a binary mask (H, W) as a run-length string in Fortran
    (column-major) order, as required by Kaggle.

    Format: 'start1 length1 start2 length2 ...' (1-indexed).
    Empty mask → '' (empty string).
    """
    mask_flat = np.asfortranarray(mask).flatten(order="F").astype(np.uint8)
    if mask_flat.max() == 0:
        return ""

    # Find run boundaries
    changes   = np.diff(mask_flat, prepend=0, append=0)
    starts    = np.where(changes == 1)[0] + 1   # convert to 1-indexed
    ends      = np.where(changes == -1)[0] + 1
    lengths   = ends - starts

    rle_pairs = []
    for s, l in zip(starts, lengths):
        rle_pairs.extend([str(s), str(l)])
    return " ".join(rle_pairs)