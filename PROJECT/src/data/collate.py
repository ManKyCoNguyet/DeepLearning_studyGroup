"""N06 — Detection batch collation. Owner: Nghi; consumers: all model owners."""
def collate_fn(batch):
    """Keep variable-length detection targets as lists.

    Args:
        batch: sequence of (image_tensor, target_dict).
    Returns:
        images: list[Tensor]; targets: list[dict].
    Example:
        images, targets = next(iter(DataLoader(ds, collate_fn=collate_fn)))
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    images, targets = zip(*batch)
    return list(images), list(targets)
