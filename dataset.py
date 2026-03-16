# """
# Dataset & data loading for TB bacilli segmentation with SegFormer B4.
# Supports DDS3-style IMAGE/MASK subfolder layout.
# Includes heavy data augmentation to improve real-world generalization
# and reduce false positives on negative images.
# """

# import os
# import logging
# from typing import List, Tuple, Optional

# import albumentations as A
# import cv2
# import numpy as np
# import torch
# from albumentations.pytorch import ToTensorV2
# from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# logger = logging.getLogger(__name__)


# def collect_image_mask_pairs(
#     data_root: str,
#     split: str = "TRAINING SET",
#     subfolders: Optional[List[str]] = None,
# ) -> List[Tuple[str, str, str]]:
#     """
#     Collect (image_path, mask_path, subfolder_name) tuples.
#     """
#     split_dir = os.path.join(data_root, split)
#     if not os.path.isdir(split_dir):
#         raise FileNotFoundError(f"Split directory not found: {split_dir}")

#     if subfolders is None:
#         subfolders = sorted([
#             d for d in os.listdir(split_dir)
#             if os.path.isdir(os.path.join(split_dir, d))
#         ])

#     pairs = []
#     for sf in subfolders:
#         img_dir = os.path.join(split_dir, sf, "IMAGE")
#         mask_dir = os.path.join(split_dir, sf, "MASK")
#         if not os.path.isdir(img_dir):
#             logger.warning(f"IMAGE dir not found: {img_dir}")
#             continue

#         for fname in sorted(os.listdir(img_dir)):
#             if not fname.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg', '.tif')):
#                 continue
#             img_path = os.path.join(img_dir, fname)
#             mask_path = os.path.join(mask_dir, fname)
#             if not os.path.isfile(mask_path):
#                 logger.warning(f"Mask missing for {img_path}")
#                 continue
#             pairs.append((img_path, mask_path, sf))

#     logger.info(f"Collected {len(pairs)} image-mask pairs from {split}")
#     return pairs


# def get_train_transforms(image_size: int = 512, aug_cfg: dict = None) -> A.Compose:
#     aug = aug_cfg or {}

#     return A.Compose([
#         # ── Spatial ──────────────────────────────────────────────────
#         A.RandomResizedCrop(
#             height=image_size, width=image_size,
#             scale=aug.get("random_crop_scale", [0.4, 1.0]),
#             ratio=(0.75, 1.333),
#             interpolation=cv2.INTER_LINEAR,
#         ),
#         A.HorizontalFlip(p=aug.get("flip_p", 0.5)),
#         A.VerticalFlip(p=aug.get("flip_p", 0.5)),
#         A.RandomRotate90(p=aug.get("rotate90_p", 0.5)),
#         A.Rotate(
#             limit=aug.get("rotate_limit", 30),
#             interpolation=cv2.INTER_LINEAR,
#             border_mode=cv2.BORDER_REFLECT_101,
#             p=aug.get("rotate_p", 0.4),
#         ),
#         A.Perspective(scale=(0.02, 0.06), p=aug.get("perspective_p", 0.3)),
#         A.ElasticTransform(
#             alpha=aug.get("elastic_alpha", 60),
#             sigma=aug.get("elastic_sigma", 6),
#             p=aug.get("elastic_p", 0.3),
#         ),

#         # ── Colour / intensity ────────────────────────────────────────
#         A.OneOf([
#             A.ColorJitter(
#                 brightness=aug.get("jitter_brightness", 0.3),
#                 contrast=aug.get("jitter_contrast", 0.3),
#                 saturation=aug.get("jitter_saturation", 0.2),
#                 hue=aug.get("jitter_hue", 0.08),
#                 p=1.0,
#             ),
#             A.RandomBrightnessContrast(
#                 brightness_limit=aug.get("brightness_limit", 0.25),
#                 contrast_limit=aug.get("contrast_limit", 0.25),
#                 p=1.0,
#             ),
#         ], p=aug.get("color_p", 0.6)),
#         A.CLAHE(
#             clip_limit=aug.get("clahe_clip", 4.0),
#             tile_grid_size=(8, 8),
#             p=aug.get("clahe_p", 0.3),
#         ),
#         A.HueSaturationValue(
#             hue_shift_limit=aug.get("hsv_hue", 10),
#             sat_shift_limit=aug.get("hsv_sat", 20),
#             val_shift_limit=aug.get("hsv_val", 20),
#             p=aug.get("hsv_p", 0.3),
#         ),
#         A.ChannelShuffle(p=aug.get("channel_shuffle_p", 0.1)),

#         # ── Noise / blur ──────────────────────────────────────────────
#         A.OneOf([
#             A.GaussianBlur(blur_limit=tuple(aug.get("blur_limit", [3, 7])), p=1.0),
#             A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
#             A.MultiplicativeNoise(multiplier=(0.85, 1.15), per_channel=True, p=1.0),
#         ], p=aug.get("noise_p", 0.5)),
#         A.OneOf([
#             A.GaussianBlur(blur_limit=aug.get("blur_limit", [3, 7]), p=1.0),
#             A.MedianBlur(blur_limit=5, p=1.0),
#             A.Defocus(radius=(1, 3), p=1.0),
#         ], p=aug.get("blur_p", 0.35)),
#         A.ImageCompression(
#             quality_lower=aug.get("jpeg_quality_low", 60),
#             quality_upper=aug.get("jpeg_quality_high", 95),
#             p=aug.get("jpeg_p", 0.2),
#         ),

#         # ── Dropout / occlusion ───────────────────────────────────────
#         A.CoarseDropout(
#             max_holes=aug.get("dropout_max_holes", 6),
#             min_holes=1,
#             max_height=aug.get("dropout_max_size", 32),
#             min_height=8,
#             max_width=aug.get("dropout_max_size", 32),
#             min_width=8,
#             fill_value=0,
#             p=aug.get("dropout_p", 0.2),
#         ),

#         # ── Normalize & convert ───────────────────────────────────────
#         A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#         ToTensorV2(),
#     ])
    
# def get_val_transforms(image_size: int = 512) -> A.Compose:
#     return A.Compose([
#         A.Resize(image_size, image_size),
#         A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#         ToTensorV2(),
#     ])


# class TBDataset(Dataset):
#     def __init__(self, pairs: List[Tuple[str, str, str]], transform=None):
#         self.pairs = pairs
#         self.transform = transform

#     def __len__(self):
#         return len(self.pairs)

#     def __getitem__(self, idx):
#         img_path, mask_path, _ = self.pairs[idx]
#         image = cv2.imread(img_path, cv2.IMREAD_COLOR)
#         image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#         mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
#         mask = (mask > 127).astype(np.uint8)

#         if self.transform:
#             augmented = self.transform(image=image, mask=mask)
#             image = augmented["image"]
#             mask = augmented["mask"].long()

#         return image, mask


# def build_dataloaders(cfg: dict) -> dict:
#     """Build train/val/test dataloaders from config."""
#     data_cfg = cfg["data"]
#     aug_cfg    = cfg.get("augmentation", {})
#     data_root = data_cfg["data_root"]
#     image_size = data_cfg.get("image_size", 512)
#     batch_size = data_cfg.get("batch_size", 8)
#     num_workers = data_cfg.get("num_workers", 4)

#     loaders = {}

#     # Training
#     train_subs = data_cfg.get("train_subfolders", None)
#     train_pairs = collect_image_mask_pairs(data_root, "TRAINING SET", train_subs)
#     train_ds = TBDataset(train_pairs, get_train_transforms(image_size, aug_cfg))

#     # Weighted sampling
#     subfolder_weights = data_cfg.get("subfolder_weights", {})
#     if subfolder_weights:
#         weights = [subfolder_weights.get(p[2], 1.0) for p in train_pairs]
#         sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
#         loaders["train"] = DataLoader(
#             train_ds, batch_size=batch_size, sampler=sampler,
#             num_workers=num_workers, pin_memory=True, drop_last=True,
#         )
#     else:
#         loaders["train"] = DataLoader(
#             train_ds, batch_size=batch_size, shuffle=True,
#             num_workers=num_workers, pin_memory=True, drop_last=True,
#         )

#     # Validation
#     val_subs = data_cfg.get("val_subfolders", None)
#     val_pairs = collect_image_mask_pairs(data_root, "VALIDATION SET", val_subs)
#     val_ds = TBDataset(val_pairs, get_val_transforms(image_size))
#     loaders["val"] = DataLoader(
#         val_ds, batch_size=batch_size, shuffle=False,
#         num_workers=num_workers, pin_memory=True,
#     )

#     # Test
#     test_subs = data_cfg.get("test_subfolders", None)
#     test_pairs = collect_image_mask_pairs(data_root, "TEST SET", test_subs)
#     test_ds = TBDataset(test_pairs, get_val_transforms(image_size))
#     loaders["test"] = DataLoader(
#         test_ds, batch_size=batch_size, shuffle=False,
#         num_workers=num_workers, pin_memory=True,
#     )

#     return loaders


"""
Dataset & data loading for TB bacilli segmentation with SegFormer B4.
Supports DDS3-style IMAGE/MASK subfolder layout.

Features:
  - Config-driven augmentation via get_train_transforms(image_size, aug_cfg)
  - RAM caching (cache_in_ram: true in config) — eliminates disk I/O after startup
  - Weighted sampling fully preserved under DDP — subfolder_weights from config
    are honoured even with torchrun multi-GPU via pre-computed index sharding
  - persistent_workers + prefetch_factor for CPU pipeline efficiency
"""

import os
import logging
from typing import List, Tuple, Optional

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import (
    Dataset, DataLoader, WeightedRandomSampler,
    DistributedSampler, SubsetRandomSampler,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Pair collection
# =============================================================================

def collect_image_mask_pairs(
    data_root: str,
    split: str = "TRAINING SET",
    subfolders: Optional[List[str]] = None,
) -> List[Tuple[str, str, str]]:
    """
    Collect (image_path, mask_path, subfolder_name) tuples from
    DDS3-style IMAGE/MASK subfolder layout.
    """
    split_dir = os.path.join(data_root, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    if subfolders is None:
        subfolders = sorted([
            d for d in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, d))
        ])

    pairs = []
    for sf in subfolders:
        img_dir  = os.path.join(split_dir, sf, "IMAGE")
        mask_dir = os.path.join(split_dir, sf, "MASK")
        if not os.path.isdir(img_dir):
            logger.warning(f"IMAGE dir not found: {img_dir}")
            continue

        for fname in sorted(os.listdir(img_dir)):
            if not fname.lower().endswith(
                    ('.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                continue
            img_path  = os.path.join(img_dir,  fname)
            mask_path = os.path.join(mask_dir, fname)
            if not os.path.isfile(mask_path):
                logger.warning(f"Mask missing for {img_path}")
                continue
            pairs.append((img_path, mask_path, sf))

    logger.info(f"Collected {len(pairs)} image-mask pairs from {split}")
    return pairs


# =============================================================================
# Weighted index sampler — works under both DDP and single-GPU
# =============================================================================

def build_weighted_indices(
    pairs: List[Tuple[str, str, str]],
    subfolder_weights: dict,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42,
    epoch: int = 0,
) -> List[int]:
    """
    Build a list of weighted-sampled indices for one epoch.
    Under DDP, shards the indices so each rank gets a non-overlapping subset
    of the same weighted draw — preserving class balance on every rank.

    Called once at startup and then again each epoch (via regenerate_weighted_indices
    in train.py) so shuffling varies per epoch.
    """
    weights = torch.DoubleTensor(
        [subfolder_weights.get(p[2], 1.0) for p in pairs]
    )

    # Use epoch as seed offset so each epoch has different sampling
    g = torch.Generator()
    g.manual_seed(seed + epoch)

    # Draw a full epoch's worth of indices with replacement
    all_indices = torch.multinomial(
        weights, num_samples=len(pairs), replacement=True, generator=g
    ).tolist()

    # Shard: rank 0 gets indices [0, world_size, 2*world_size, ...]
    #        rank 1 gets indices [1, world_size+1, ...]
    rank_indices = all_indices[rank::world_size]

    return rank_indices


# =============================================================================
# Transforms
# =============================================================================

def get_train_transforms(image_size: int = 512,
                         aug_cfg: dict = None) -> A.Compose:
    """
    Config-driven training augmentation pipeline.
    All parameters fall back to safe defaults if aug_cfg is None or key missing.
    """
    aug = aug_cfg or {}

    return A.Compose([
        # ── Spatial ──────────────────────────────────────────────────
        A.RandomResizedCrop(
            height=image_size, width=image_size,
            scale=aug.get("random_crop_scale", [0.4, 1.0]),
            ratio=(0.75, 1.333),
            interpolation=cv2.INTER_LINEAR,
        ),
        A.HorizontalFlip(p=aug.get("flip_p", 0.5)),
        A.VerticalFlip(p=aug.get("flip_p", 0.5)),
        A.RandomRotate90(p=aug.get("rotate90_p", 0.5)),
        A.Rotate(
            limit=aug.get("rotate_limit", 45),
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REFLECT_101,
            p=aug.get("rotate_p", 0.4),
        ),
        A.Perspective(
            scale=(0.02, 0.06),
            p=aug.get("perspective_p", 0.3),
        ),
        A.ElasticTransform(
            alpha=aug.get("elastic_alpha", 60),
            sigma=aug.get("elastic_sigma", 6),
            p=aug.get("elastic_p", 0.3),
        ),

        # ── Colour / stain variation ──────────────────────────────────
        A.OneOf([
            A.ColorJitter(
                brightness =aug.get("jitter_brightness", 0.3),
                contrast   =aug.get("jitter_contrast",   0.3),
                saturation =aug.get("jitter_saturation", 0.2),
                hue        =aug.get("jitter_hue",        0.08),
                p=1.0,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=aug.get("brightness_limit", 0.25),
                contrast_limit  =aug.get("contrast_limit",   0.25),
                p=1.0,
            ),
        ], p=aug.get("color_p", 0.6)),
        A.CLAHE(
            clip_limit    =aug.get("clahe_clip", 4.0),
            tile_grid_size=(8, 8),
            p=aug.get("clahe_p", 0.3),
        ),
        A.HueSaturationValue(
            hue_shift_limit=aug.get("hsv_hue", 10),
            sat_shift_limit=aug.get("hsv_sat", 20),
            val_shift_limit=aug.get("hsv_val", 20),
            p=aug.get("hsv_p", 0.3),
        ),
        A.ChannelShuffle(p=aug.get("channel_shuffle_p", 0.1)),

        # ── Noise / blur ──────────────────────────────────────────────
        A.OneOf([
            A.GaussNoise(
                var_limit=tuple(aug.get("gauss_noise_var", [10.0, 50.0])),
                p=1.0,
            ),
            A.ISONoise(
                color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
            A.MultiplicativeNoise(
                multiplier=(0.85, 1.15), per_channel=True, p=1.0),
        ], p=aug.get("noise_p", 0.5)),
        A.OneOf([
            A.GaussianBlur(
                blur_limit=tuple(aug.get("blur_limit", [3, 7])), p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
            A.Defocus(radius=(1, 3), p=1.0),
        ], p=aug.get("blur_p", 0.35)),
        A.ImageCompression(
            quality_lower=aug.get("jpeg_quality_low",  60),
            quality_upper=aug.get("jpeg_quality_high", 95),
            p=aug.get("jpeg_p", 0.2),
        ),

        # ── Dropout / occlusion ───────────────────────────────────────
        A.CoarseDropout(
            max_holes =aug.get("dropout_max_holes", 6),
            min_holes =1,
            max_height=aug.get("dropout_max_size", 32),
            min_height=8,
            max_width =aug.get("dropout_max_size", 32),
            min_width =8,
            fill_value=0,
            p=aug.get("dropout_p", 0.2),
        ),

        # ── Normalize & convert ───────────────────────────────────────
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = 512) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


# =============================================================================
# Dataset
# =============================================================================

class TBDataset(Dataset):
    """
    TB bacilli segmentation dataset.
    Optionally caches all images/masks into RAM on construction
    to eliminate disk I/O during training (cache_in_ram=True).
    """

    def __init__(self,
                 pairs: List[Tuple[str, str, str]],
                 transform=None,
                 cache_in_ram: bool = False):
        self.pairs     = pairs
        self.transform = transform
        self.cache     = {}

        if cache_in_ram:
            print(f"  Caching {len(pairs)} image-mask pairs into RAM ...",
                  flush=True)
            for i, (img_path, mask_path, _) in enumerate(pairs):
                img  = cv2.imread(img_path,  cv2.IMREAD_COLOR)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise IOError(f"Cannot read image: {img_path}")
                if mask is None:
                    raise IOError(f"Cannot read mask:  {mask_path}")
                self.cache[i] = (img, mask)
                if (i + 1) % 2000 == 0:
                    print(f"    {i+1}/{len(pairs)} loaded", flush=True)
            print(f"  Cache complete — {len(self.cache)} pairs in RAM.\n",
                  flush=True)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        if self.cache:
            img, mask = self.cache[idx]
            image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_path, mask_path, _ = self.pairs[idx]
            image = cv2.cvtColor(
                cv2.imread(img_path, cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        mask = (mask > 127).astype(np.uint8)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image     = augmented["image"]
            mask      = augmented["mask"].long()

        return image, mask


# =============================================================================
# Dataloaders
# =============================================================================

def build_dataloaders(cfg: dict,
                      rank: int = 0,
                      world_size: int = 1,
                      epoch: int = 0) -> dict:
    """
    Build train/val/test DataLoaders.

    All config values honoured including subfolder_weights under DDP.

    Args:
        cfg:        Full config dict.
        rank:       Current process rank (0 for single-GPU / non-DDP).
        world_size: Total number of processes (1 for single-GPU / non-DDP).
        epoch:      Current epoch — used to vary weighted sampling per epoch.
    """
    data_cfg    = cfg["data"]
    aug_cfg     = cfg.get("augmentation", {})
    data_root   = data_cfg["data_root"]
    image_size  = data_cfg.get("image_size", 512)
    batch_size  = data_cfg.get("batch_size", 8)
    num_workers = data_cfg.get("num_workers", 4)
    cache       = data_cfg.get("cache_in_ram", False)
    seed        = cfg.get("seed", 42)
    ddp         = world_size > 1

    subfolder_weights = data_cfg.get("subfolder_weights", {})

    # ── Training set ──────────────────────────────────────────────────
    train_subs  = data_cfg.get("train_subfolders", None)
    train_pairs = collect_image_mask_pairs(data_root, "TRAINING SET", train_subs)
    train_ds    = TBDataset(
        train_pairs,
        get_train_transforms(image_size, aug_cfg),
        cache_in_ram=cache,
    )

    if subfolder_weights:
        if ddp:
            # ── DDP + weighted sampling ───────────────────────────────
            # Build weighted index draw, shard across ranks.
            # Each rank gets a non-overlapping slice of the same weighted
            # draw so class balance is preserved on every GPU.
            rank_indices  = build_weighted_indices(
                train_pairs, subfolder_weights,
                rank=rank, world_size=world_size,
                seed=seed, epoch=epoch,
            )
            train_sampler = SubsetRandomSampler(rank_indices)
            logger.info(
                f"[rank {rank}] Weighted DDP sampler: "
                f"{len(rank_indices)} indices from {len(train_pairs)} pairs"
            )
        else:
            # ── Single-GPU weighted sampling ──────────────────────────
            weights       = [subfolder_weights.get(p[2], 1.0)
                             for p in train_pairs]
            train_sampler = WeightedRandomSampler(
                weights, len(weights), replacement=True
            )
    else:
        train_sampler = None

    train_loader = DataLoader(
        train_ds,
        batch_size  =batch_size,
        sampler     =train_sampler,
        shuffle     =(train_sampler is None),   # shuffle only if no sampler
        num_workers =num_workers,
        pin_memory  =True,
        drop_last   =True,
        prefetch_factor   =4,
        persistent_workers=True,
    )

    loaders = {"train": train_loader}

    # ── Validation and test sets ──────────────────────────────────────
    for split_name, loader_key, subs_key in [
        ("VALIDATION SET", "val",  "val_subfolders"),
        ("TEST SET",       "test", "test_subfolders"),
    ]:
        subs  = data_cfg.get(subs_key, None)
        pairs = collect_image_mask_pairs(data_root, split_name, subs)
        ds    = TBDataset(
            pairs,
            get_val_transforms(image_size),
            cache_in_ram=cache,
        )

        if ddp:
            # Val/test: DistributedSampler is correct here — no weighting needed
            val_sampler = DistributedSampler(
                ds, num_replicas=world_size, rank=rank,
                shuffle=False, drop_last=False,
            )
            loaders[loader_key] = DataLoader(
                ds,
                batch_size        =batch_size,
                sampler           =val_sampler,
                num_workers       =num_workers,
                pin_memory        =True,
                prefetch_factor   =4,
                persistent_workers=True,
            )
        else:
            loaders[loader_key] = DataLoader(
                ds,
                batch_size        =batch_size,
                shuffle           =False,
                num_workers       =num_workers,
                pin_memory        =True,
                prefetch_factor   =4,
                persistent_workers=True,
            )

    return loaders


def regenerate_weighted_sampler(loaders: dict,
                                cfg: dict,
                                rank: int,
                                world_size: int,
                                epoch: int):
    """
    Regenerate weighted training indices for the current epoch.
    Call this at the start of each epoch in train.py to vary sampling.
    Only needed under DDP — single-GPU WeightedRandomSampler auto-resamples.
    """
    if world_size <= 1:
        return   # single-GPU handles this automatically

    data_cfg          = cfg["data"]
    subfolder_weights = data_cfg.get("subfolder_weights", {})
    if not subfolder_weights:
        return   # no weights configured — DistributedSampler already set

    train_pairs  = loaders["train"].dataset.pairs
    seed         = cfg.get("seed", 42)
    rank_indices = build_weighted_indices(
        train_pairs, subfolder_weights,
        rank=rank, world_size=world_size,
        seed=seed, epoch=epoch,
    )
    loaders["train"].sampler.indices = rank_indices

