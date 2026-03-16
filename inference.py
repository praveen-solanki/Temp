
# """
# Inference module for SegFormer B4.

# GPU execution model
# ───────────────────
#   Every step after raw image I/O runs on the GPU:

#     CPU (num_workers)          GPU
#     ─────────────────          ────────────────────────────────────────
#     read_image  ──pin_memory──▶  HWC uint8 → CHW float32
#                                  reflect-pad
#                                  unfold → (N_tiles × C × P × P) tensor
#                                  normalize  (mean/std as CUDA constants)
#                                  forward pass in tile_batch_size chunks
#                                  gaussian blend accumulation
#                                  threshold → binary mask

#   DataLoader (num_workers) only handles raw image I/O; nothing else touches CPU.

# Config knobs  (inference section of segformer_config.yaml)
# ──────────────────────────────────────────────────────────
#   use_patching     bool   master toggle                        (default true)
#   patch_size       int    tile size fed to the model           (default 512)
#   patch_overlap    int    pixel overlap between adjacent tiles (default 64)
#   patch_blend      bool   gaussian blend on overlap regions    (default true)
#   tile_batch_size  int    tiles per GPU forward pass           (default 8)
#   num_workers      int    CPU workers for image I/O only       (default 4)
# """

# import argparse
# import logging
# import os
# import time
# import csv

# import albumentations as A
# import cv2
# import numpy as np
# import torch
# import torch.nn.functional as F
# from albumentations.pytorch import ToTensorV2
# from torch.amp import autocast
# from torch.utils.data import DataLoader, Dataset
# from tqdm import tqdm

# from segformer_b4.model import build_segformer
# from segformer_b4.utils import (
#     get_device, load_checkpoint, load_config,
#     read_image, save_image, detect_bacilli, detection_summary,
#     create_overlay_with_count,
# )

# logger = logging.getLogger(__name__)

# # ImageNet stats as module-level constants (moved to GPU on first use)
# _MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
# _STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# # ---------------------------------------------------------------------------
# # GPU helpers
# # ---------------------------------------------------------------------------

# def _gpu_normalize(x: torch.Tensor, device: torch.device) -> torch.Tensor:
#     """
#     Normalise a B×C×H×W float32 tensor (values 0–1) in-place on GPU.
#     ~10× faster than albumentations on CPU for large tile batches.
#     """
#     global _MEAN, _STD
#     if _MEAN.device != device:
#         _MEAN = _MEAN.to(device)
#         _STD  = _STD.to(device)
#     return x.sub_(_MEAN).div_(_STD)


# def _gpu_gaussian_kernel(size: int, device: torch.device) -> torch.Tensor:
#     """2-D gaussian weight map as a CUDA tensor."""
#     sigma  = size / 6.0
#     ax     = torch.linspace(-(size - 1) / 2.0, (size - 1) / 2.0, size,
#                             device=device)
#     gauss  = torch.exp(-0.5 * ax ** 2 / sigma ** 2)
#     kernel = torch.outer(gauss, gauss)
#     return kernel / kernel.max()


# def _gpu_pad(img_tensor: torch.Tensor, patch_size: int, stride: int):
#     """
#     Reflect-pad a C×H×W GPU tensor so every pixel is covered by a full tile.
#     Returns (padded_tensor, orig_h, orig_w).
#     """
#     _, orig_h, orig_w = img_tensor.shape

#     def _pad(dim):
#         return patch_size - dim if dim <= patch_size \
#                else (stride - (dim - patch_size) % stride) % stride

#     ph = _pad(orig_h)
#     pw = _pad(orig_w)
#     # F.pad expects (left, right, top, bottom) for last two dims
#     padded = F.pad(img_tensor.unsqueeze(0), (0, pw, 0, ph),
#                    mode="reflect").squeeze(0)
#     return padded, orig_h, orig_w


# def _extract_tiles_gpu(padded: torch.Tensor,
#                         patch_size: int,
#                         stride: int) -> tuple:
#     """
#     Extract all sliding-window tiles from a C×H×W GPU tensor using unfold.

#     Returns:
#         tiles      : N × C × patch_size × patch_size  (GPU float32, 0-1)
#         positions  : N × 2  [[y0,x0], ...]            (CPU int list)
#         n_h, n_w   : grid dimensions
#     """
#     C, H, W = padded.shape

#     # unfold over height then width
#     # result: C × n_h × n_w × patch_size × patch_size
#     tiles = padded.unfold(1, patch_size, stride).unfold(2, patch_size, stride)
#     n_h, n_w = tiles.shape[1], tiles.shape[2]

#     # → N × C × patch_size × patch_size   (contiguous for fast downstream ops)
#     tiles = tiles.permute(1, 2, 0, 3, 4).reshape(-1, C, patch_size, patch_size).contiguous()

#     # Build position list on CPU (cheap)
#     positions = [
#         (y * stride, x * stride)
#         for y in range(n_h)
#         for x in range(n_w)
#     ]
#     return tiles, positions, n_h, n_w


# # ---------------------------------------------------------------------------
# # Raw-image Dataset  — CPU workers handle I/O only
# # ---------------------------------------------------------------------------

# class RawImageDataset(Dataset):
#     """
#     Returns raw uint8 numpy images + their index.
#     All heavy lifting (pad, tile, normalise, infer) happens on GPU after loading.
#     """
#     def __init__(self, image_paths: list):
#         self.image_paths = image_paths

#     def __len__(self):
#         return len(self.image_paths)

#     def __getitem__(self, idx):
#         img = read_image(self.image_paths[idx])   # H×W×3 uint8 numpy
#         return img, idx


# def _collate_raw(batch):
#     """Keep variable-size images as a plain list — no stacking."""
#     return batch   # list of (np.ndarray, int)


# # ---------------------------------------------------------------------------
# # Core GPU inference for a single image tensor
# # ---------------------------------------------------------------------------

# def _infer_image_gpu(
#         model: torch.nn.Module,
#         img_tensor: torch.Tensor,      # C×H×W uint8 on GPU
#         device: torch.device,
#         patch_size: int,
#         stride: int,
#         gauss: torch.Tensor,           # patch_size × patch_size on GPU
#         tile_batch_size: int,
#         threshold: float,
# ) -> torch.Tensor:
#     """
#     Full pipeline on GPU:
#       pad → unfold tiles → normalize → batched forward → blend → threshold

#     Returns binary mask as a  H × W  uint8 CPU numpy array.
#     """
#     # 1. float32 + normalize to 0-1
#     img_f = img_tensor.float().div(255.0)            # C×H×W  [0,1]

#     # 2. pad
#     padded, orig_h, orig_w = _gpu_pad(img_f, patch_size, stride)
#     pad_h, pad_w = padded.shape[1], padded.shape[2]

#     # 3. extract tiles
#     tiles, positions, _, _ = _extract_tiles_gpu(padded, patch_size, stride)
#     # tiles: N × C × P × P  (0-1 float32, GPU)

#     # 4. normalize (ImageNet mean/std) in-place — entire tile bank at once
#     _gpu_normalize(tiles, device)

#     # 5. accumulators on GPU
#     prob_acc   = torch.zeros(pad_h, pad_w, device=device, dtype=torch.float32)
#     weight_acc = torch.zeros(pad_h, pad_w, device=device, dtype=torch.float32)

#     n_tiles = tiles.shape[0]

#     # 6. batched forward passes
#     with torch.no_grad():
#         for start in range(0, n_tiles, tile_batch_size):
#             batch = tiles[start: start + tile_batch_size]          # B×C×P×P

#             with autocast("cuda", enabled=device.type == "cuda"):
#                 logits = model(batch)
#                 logits = F.interpolate(logits, size=(patch_size, patch_size),
#                                        mode="bilinear", align_corners=False)

#             probs = torch.softmax(logits, dim=1)[:, 1]            # B×P×P

#             for prob, (y, x) in zip(probs, positions[start: start + tile_batch_size]):
#                 prob_acc  [y: y + patch_size, x: x + patch_size] += prob   * gauss
#                 weight_acc[y: y + patch_size, x: x + patch_size] += gauss

#     # 7. normalise blend, crop padding, threshold — all on GPU
#     weight_acc.clamp_(min=1e-6)
#     prob_full = (prob_acc / weight_acc)[:orig_h, :orig_w]
#     mask_gpu  = (prob_full > threshold).to(torch.uint8)

#     return mask_gpu.cpu().numpy()


# # ---------------------------------------------------------------------------
# # Folder patched inference  — parallel I/O + full GPU pipeline
# # ---------------------------------------------------------------------------

# def infer_folder_patched(
#         model: torch.nn.Module,
#         image_paths: list,
#         device: torch.device,
#         patch_size: int      = 512,
#         patch_overlap: int   = 64,
#         patch_blend: bool    = True,
#         tile_batch_size: int = 8,
#         num_workers: int     = 4,
#         threshold: float     = 0.5,
#         min_area: int        = 10,
# ) -> list:
#     """
#     Process a list of high-res images.
#     CPU workers load raw images; all tile ops run on GPU.
#     """
#     stride = patch_size - patch_overlap
#     gauss  = (_gpu_gaussian_kernel(patch_size, device) if patch_blend
#               else torch.ones(patch_size, patch_size, device=device))

#     loader = DataLoader(
#         RawImageDataset(image_paths),
#         batch_size      = 1,           # one image at a time into GPU memory
#         shuffle         = False,
#         num_workers     = num_workers,
#         collate_fn      = _collate_raw,
#         pin_memory      = False,       # numpy arrays — pin_memory N/A
#         prefetch_factor = 2 if num_workers > 0 else None,
#         persistent_workers = (num_workers > 0),
#     )

#     results = [None] * len(image_paths)

#     for batch in tqdm(loader, desc="Images"):
#         img_np, img_idx = batch[0]      # unwrap collate list + batch-of-1

#         # Move raw image to GPU as CHW uint8
#         img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).to(device)

#         pred_mask = _infer_image_gpu(
#             model, img_tensor, device,
#             patch_size, stride, gauss, tile_batch_size, threshold,
#         )

#         detections = detect_bacilli(pred_mask, min_area)
#         summary    = detection_summary(detections)
#         overlay    = create_overlay_with_count(img_np, pred_mask, detections)

#         results[img_idx] = {
#             "image":      img_np,
#             "mask":       pred_mask,
#             "overlay":    overlay,
#             "detections": detections,
#             "summary":    summary,
#         }

#     return results


# # ---------------------------------------------------------------------------
# # Single-image patched inference  (--image CLI / standalone)
# # ---------------------------------------------------------------------------

# def infer_single_patched(
#         model: torch.nn.Module,
#         image_path: str,
#         device: torch.device,
#         patch_size: int      = 512,
#         patch_overlap: int   = 64,
#         patch_blend: bool    = True,
#         tile_batch_size: int = 8,
#         threshold: float     = 0.5,
#         min_area: int        = 10,
# ) -> dict:
#     results = infer_folder_patched(
#         model, [image_path], device,
#         patch_size      = patch_size,
#         patch_overlap   = patch_overlap,
#         patch_blend     = patch_blend,
#         tile_batch_size = tile_batch_size,
#         num_workers     = 0,
#         threshold       = threshold,
#         min_area        = min_area,
#     )
#     return results[0]


# # ---------------------------------------------------------------------------
# # Plain resize inference  (fallback when use_patching: false)
# # ---------------------------------------------------------------------------

# def get_inference_transform(image_size: int = 512) -> A.Compose:
#     return A.Compose([
#         A.Resize(image_size, image_size),
#         A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#         ToTensorV2(),
#     ])


# def infer_single(
#         model: torch.nn.Module,
#         image_path: str,
#         device: torch.device,
#         image_size: int  = 512,
#         threshold: float = 0.5,
#         min_area: int    = 10,
# ) -> dict:
#     image  = read_image(image_path)
#     orig_h, orig_w = image.shape[:2]

#     inp = get_inference_transform(image_size)(image=image)["image"] \
#               .unsqueeze(0).to(device)

#     model.eval()
#     with torch.no_grad():
#         with autocast("cuda", enabled=device.type == "cuda"):
#             logits = model(inp)
#             logits = F.interpolate(logits, size=(image_size, image_size),
#                                    mode="bilinear", align_corners=False)
#         pred_mask = (torch.softmax(logits, dim=1)[0, 1] > threshold) \
#                         .cpu().numpy().astype(np.uint8)

#     if pred_mask.shape != (orig_h, orig_w):
#         pred_mask = cv2.resize(pred_mask, (orig_w, orig_h),
#                                interpolation=cv2.INTER_NEAREST)

#     detections = detect_bacilli(pred_mask, min_area)
#     summary    = detection_summary(detections)
#     overlay    = create_overlay_with_count(image, pred_mask, detections)
#     return {"image": image, "mask": pred_mask, "overlay": overlay,
#             "detections": detections, "summary": summary}


# # ---------------------------------------------------------------------------
# # Unified dispatcher
# # ---------------------------------------------------------------------------

# def infer_image(model, image_path, device, cfg) -> dict:
#     inf_cfg  = cfg.get("inference",   {})
#     post_cfg = cfg.get("postprocess", {})

#     if inf_cfg.get("use_patching", True):
#         return infer_single_patched(
#             model           = model,
#             image_path      = image_path,
#             device          = device,
#             patch_size      = inf_cfg.get("patch_size",      512),
#             patch_overlap   = inf_cfg.get("patch_overlap",    64),
#             patch_blend     = inf_cfg.get("patch_blend",     True),
#             tile_batch_size = inf_cfg.get("tile_batch_size",    8),
#             threshold       = post_cfg.get("conf_threshold",  0.5),
#             min_area        = post_cfg.get("min_area",         10),
#         )
#     else:
#         return infer_single(
#             model      = model,
#             image_path = image_path,
#             device     = device,
#             image_size = cfg["data"].get("image_size", 512),
#             threshold  = post_cfg.get("conf_threshold", 0.5),
#             min_area   = post_cfg.get("min_area",       10),
#         )


# # ---------------------------------------------------------------------------
# # Folder inference
# # ---------------------------------------------------------------------------

# def infer_folder(cfg, checkpoint_path, folder_path, output_dir=None):
#     logging.basicConfig(level=logging.INFO)
#     device = get_device()

#     model_cfg = cfg["model"]
#     model = build_segformer(
#         variant     = model_cfg.get("variant", "b4"),
#         num_classes = model_cfg.get("num_classes", 2),
#     )
#     load_checkpoint(checkpoint_path, model, device=device)
#     model = model.to(device)
#     model.eval()

#     output_dir  = output_dir or cfg.get("inference", {}).get("output_dir", "outputs/segformer")
#     mask_dir    = os.path.join(output_dir, "masks")
#     overlay_dir = os.path.join(output_dir, "overlays")
#     os.makedirs(mask_dir,    exist_ok=True)
#     os.makedirs(overlay_dir, exist_ok=True)

#     image_files = sorted([
#         f for f in os.listdir(folder_path)
#         if f.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg', '.tif'))
#     ])
#     if not image_files:
#         logger.warning(f"No images found in {folder_path}")
#         return []

#     image_paths  = [os.path.join(folder_path, f) for f in image_files]
#     inf_cfg      = cfg.get("inference",   {})
#     post_cfg     = cfg.get("postprocess", {})
#     use_patching = inf_cfg.get("use_patching", True)

#     mode_str = (
#         f"patching  patch={inf_cfg.get('patch_size', 512)}  "
#         f"overlap={inf_cfg.get('patch_overlap', 64)}  "
#         f"tile_batch={inf_cfg.get('tile_batch_size', 8)}  "
#         f"num_workers={inf_cfg.get('num_workers', 4)}"
#         if use_patching else "resize"
#     )
#     logger.info(f"Processing {len(image_files)} images | mode: {mode_str}")

#     t0 = time.time()

#     if use_patching:
#         results_list = infer_folder_patched(
#             model           = model,
#             image_paths     = image_paths,
#             device          = device,
#             patch_size      = inf_cfg.get("patch_size",      512),
#             patch_overlap   = inf_cfg.get("patch_overlap",    64),
#             patch_blend     = inf_cfg.get("patch_blend",     True),
#             tile_batch_size = inf_cfg.get("tile_batch_size",    8),
#             num_workers     = inf_cfg.get("num_workers",        4),
#             threshold       = post_cfg.get("conf_threshold",  0.5),
#             min_area        = post_cfg.get("min_area",         10),
#         )
#     else:
#         results_list = [
#             infer_single(
#                 model, p, device,
#                 image_size = cfg["data"].get("image_size", 512),
#                 threshold  = post_cfg.get("conf_threshold", 0.5),
#                 min_area   = post_cfg.get("min_area",       10),
#             )
#             for p in tqdm(image_paths, desc="SegFormer Inference (resize)")
#         ]

#     elapsed = time.time() - t0
#     logger.info(f"Done — {len(image_files)} images in {elapsed:.1f}s "
#                 f"({elapsed / len(image_files):.2f}s/image)")

#     all_results = []
#     for fname, result in zip(image_files, results_list):
#         stem = os.path.splitext(fname)[0]
#         save_image(result["mask"] * 255, os.path.join(mask_dir,    f"{stem}_mask.png"))
#         save_image(result["overlay"],    os.path.join(overlay_dir, f"{stem}_overlay.png"))
#         all_results.append({
#             "filename":      fname,
#             "bacilli_count": result["summary"]["count"],
#             "avg_area":      result["summary"]["avg_area"],
#             "total_area":    result["summary"]["total_area"],
#             "detections":    result["detections"],
#         })

#     # ── CSV ──────────────────────────────────────────────────────────────────
#     csv_path = os.path.join(output_dir, "bacilli_results.csv")
#     with open(csv_path, "w", newline="") as f:
#         writer = csv.DictWriter(
#             f, fieldnames=["filename", "bacilli_count", "avg_area", "total_area"])
#         writer.writeheader()
#         for row in all_results:
#             writer.writerow({k: row[k] for k in writer.fieldnames})
#     logger.info(f"CSV saved → {csv_path}")

#     # ── Summary ───────────────────────────────────────────────────────────────
#     total_images        = len(all_results)
#     total_bacilli       = sum(r["bacilli_count"] for r in all_results)
#     images_with_bacilli = sum(1 for r in all_results if r["bacilli_count"] > 0)
#     avg_bacilli         = total_bacilli / total_images if total_images > 0 else 0

#     summary_path = os.path.join(output_dir, "dataset_summary.txt")
#     with open(summary_path, "w") as f:
#         f.write("SegFormer Bacilli Detection Summary\n")
#         f.write("-----------------------------------\n")
#         f.write(f"Total images           : {total_images}\n")
#         f.write(f"Images with bacilli    : {images_with_bacilli}\n")
#         f.write(f"Total bacilli detected : {total_bacilli}\n")
#         f.write(f"Avg bacilli per image  : {avg_bacilli:.2f}\n")
#         f.write(f"Inference time         : {elapsed:.1f}s  "
#                 f"({elapsed / total_images:.2f}s/image)\n")
#         f.write(f"Inference mode         : {mode_str}\n")
#     logger.info(f"Summary saved → {summary_path}")

#     return all_results


# # ---------------------------------------------------------------------------
# # CLI
# # ---------------------------------------------------------------------------

# def main():
#     parser = argparse.ArgumentParser(description="SegFormer B4 Inference")
#     parser.add_argument("--config",     type=str, required=True)
#     parser.add_argument("--checkpoint", type=str, required=True)
#     group = parser.add_mutually_exclusive_group(required=True)
#     group.add_argument("--image",  type=str)
#     group.add_argument("--folder", type=str)
#     parser.add_argument("--output_dir", type=str, default=None)
#     args = parser.parse_args()

#     cfg = load_config(args.config)

#     if args.image:
#         logging.basicConfig(level=logging.INFO)
#         device    = get_device()
#         model_cfg = cfg["model"]
#         model = build_segformer(
#             variant     = model_cfg.get("variant", "b4"),
#             num_classes = model_cfg.get("num_classes", 2),
#         )
#         load_checkpoint(args.checkpoint, model, device=device)
#         model = model.to(device)
#         result = infer_image(model, args.image, device, cfg)
#         print(f"Bacilli count : {result['summary']['count']}")
#         print(f"Total area    : {result['summary']['total_area']}")
#         print(f"Avg area      : {result['summary']['avg_area']:.1f}")
#     else:
#         infer_folder(cfg, args.checkpoint, args.folder, args.output_dir)


# if __name__ == "__main__":
#     main()







"""
Inference module for SegFormer B4.

GPU execution model
───────────────────
  Every step after raw image I/O runs on the GPU:

    CPU (num_workers)          GPU
    ─────────────────          ────────────────────────────────────────
    read_image  ──pin_memory──▶  HWC uint8 → CHW float32
                                 reflect-pad
                                 unfold → (N_tiles × C × P × P) tensor
                                 normalize  (mean/std as CUDA constants)
                                 forward pass in tile_batch_size chunks
                                 gaussian blend accumulation
                                 threshold → binary mask

  DataLoader (num_workers) only handles raw image I/O; nothing else touches CPU.

Config knobs  (inference section of segformer_config.yaml)
──────────────────────────────────────────────────────────
  use_patching     bool   master toggle                        (default true)
  patch_size       int    tile size fed to the model           (default 512)
  patch_overlap    int    pixel overlap between adjacent tiles (default 64)
  patch_blend      bool   gaussian blend on overlap regions    (default true)
  tile_batch_size  int    tiles per GPU forward pass           (default 8)
  num_workers      int    CPU workers for image I/O only       (default 4)
"""

import argparse
import logging
import os
import time
import csv

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from segformer_b4.model import build_segformer
from segformer_b4.utils import (
    get_device, load_checkpoint, load_config,
    read_image, save_image, detect_bacilli, detection_summary,
    create_overlay_with_count,
)

logger = logging.getLogger(__name__)

# ImageNet stats as module-level constants (moved to GPU on first use)
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------

def _gpu_normalize(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Normalise a B×C×H×W float32 tensor (values 0–1) in-place on GPU.
    ~10× faster than albumentations on CPU for large tile batches.
    """
    global _MEAN, _STD
    if _MEAN.device != device:
        _MEAN = _MEAN.to(device)
        _STD  = _STD.to(device)
    return x.sub_(_MEAN).div_(_STD)


def _gpu_gaussian_kernel(size: int, device: torch.device) -> torch.Tensor:
    """2-D gaussian weight map as a CUDA tensor."""
    sigma  = size / 6.0
    ax     = torch.linspace(-(size - 1) / 2.0, (size - 1) / 2.0, size,
                            device=device)
    gauss  = torch.exp(-0.5 * ax ** 2 / sigma ** 2)
    kernel = torch.outer(gauss, gauss)
    return kernel / kernel.max()


def _gpu_pad(img_tensor: torch.Tensor, patch_size: int, stride: int):
    """
    Reflect-pad a C×H×W GPU tensor so every pixel is covered by a full tile.
    Returns (padded_tensor, orig_h, orig_w).
    """
    _, orig_h, orig_w = img_tensor.shape

    def _pad(dim):
        return patch_size - dim if dim <= patch_size \
               else (stride - (dim - patch_size) % stride) % stride

    ph = _pad(orig_h)
    pw = _pad(orig_w)
    # F.pad expects (left, right, top, bottom) for last two dims
    padded = F.pad(img_tensor.unsqueeze(0), (0, pw, 0, ph),
                   mode="reflect").squeeze(0)
    return padded, orig_h, orig_w


def _extract_tiles_gpu(padded: torch.Tensor,
                        patch_size: int,
                        stride: int) -> tuple:
    """
    Extract all sliding-window tiles from a C×H×W GPU tensor using unfold.

    Returns:
        tiles      : N × C × patch_size × patch_size  (GPU float32, 0-1)
        positions  : N × 2  [[y0,x0], ...]            (CPU int list)
        n_h, n_w   : grid dimensions
    """
    C, H, W = padded.shape

    # unfold over height then width
    # result: C × n_h × n_w × patch_size × patch_size
    tiles = padded.unfold(1, patch_size, stride).unfold(2, patch_size, stride)
    n_h, n_w = tiles.shape[1], tiles.shape[2]

    # → N × C × patch_size × patch_size   (contiguous for fast downstream ops)
    tiles = tiles.permute(1, 2, 0, 3, 4).reshape(-1, C, patch_size, patch_size).contiguous()

    # Build position list on CPU (cheap)
    positions = [
        (y * stride, x * stride)
        for y in range(n_h)
        for x in range(n_w)
    ]
    return tiles, positions, n_h, n_w


# ---------------------------------------------------------------------------
# Raw-image Dataset  — CPU workers handle I/O only
# ---------------------------------------------------------------------------

class RawImageDataset(Dataset):
    """
    Returns raw uint8 numpy images + their index.
    All heavy lifting (pad, tile, normalise, infer) happens on GPU after loading.
    """
    def __init__(self, image_paths: list):
        self.image_paths = image_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = read_image(self.image_paths[idx])   # H×W×3 uint8 numpy
        return img, idx


def _collate_raw(batch):
    """Keep variable-size images as a plain list — no stacking."""
    return batch   # list of (np.ndarray, int)


# ---------------------------------------------------------------------------
# Core GPU inference for a single image tensor
# ---------------------------------------------------------------------------

def _infer_image_gpu(
        model: torch.nn.Module,
        img_tensor: torch.Tensor,      # C×H×W uint8 on GPU
        device: torch.device,
        patch_size: int,
        stride: int,
        gauss: torch.Tensor,           # patch_size × patch_size on GPU
        tile_batch_size: int,
        threshold: float,
) -> torch.Tensor:
    """
    Full pipeline on GPU:
      pad → unfold tiles → normalize → batched forward → blend → threshold

    Returns binary mask as a  H × W  uint8 CPU numpy array.
    """
    # 1. float32 + normalize to 0-1
    img_f = img_tensor.float().div(255.0)            # C×H×W  [0,1]

    # 2. pad
    padded, orig_h, orig_w = _gpu_pad(img_f, patch_size, stride)
    pad_h, pad_w = padded.shape[1], padded.shape[2]

    # 3. extract tiles
    tiles, positions, _, _ = _extract_tiles_gpu(padded, patch_size, stride)
    # tiles: N × C × P × P  (0-1 float32, GPU)

    # 4. normalize (ImageNet mean/std) in-place — entire tile bank at once
    _gpu_normalize(tiles, device)

    # 5. accumulators on GPU
    prob_acc   = torch.zeros(pad_h, pad_w, device=device, dtype=torch.float32)
    weight_acc = torch.zeros(pad_h, pad_w, device=device, dtype=torch.float32)

    n_tiles = tiles.shape[0]

    # 6. batched forward passes
    with torch.no_grad():
        for start in range(0, n_tiles, tile_batch_size):
            batch = tiles[start: start + tile_batch_size]          # B×C×P×P

            with autocast("cuda", enabled=device.type == "cuda"):
                logits = model(batch)
                logits = F.interpolate(logits, size=(patch_size, patch_size),
                                       mode="bilinear", align_corners=False)

            probs = torch.softmax(logits, dim=1)[:, 1]            # B×P×P

            for prob, (y, x) in zip(probs, positions[start: start + tile_batch_size]):
                prob_acc  [y: y + patch_size, x: x + patch_size] += prob   * gauss
                weight_acc[y: y + patch_size, x: x + patch_size] += gauss

    # 7. normalise blend, crop padding, threshold — all on GPU
    weight_acc.clamp_(min=1e-6)
    prob_full = (prob_acc / weight_acc)[:orig_h, :orig_w]
    mask_gpu  = (prob_full > threshold).to(torch.uint8)

    return mask_gpu.cpu().numpy()


# ---------------------------------------------------------------------------
# Folder patched inference  — parallel I/O + full GPU pipeline
# ---------------------------------------------------------------------------

def infer_folder_patched(
        model: torch.nn.Module,
        image_paths: list,
        device: torch.device,
        patch_size: int      = 512,
        patch_overlap: int   = 64,
        patch_blend: bool    = True,
        tile_batch_size: int = 8,
        num_workers: int     = 4,
        threshold: float     = 0.5,
        min_area: int        = 10,
) -> list:
    """
    Process a list of high-res images.
    CPU workers load raw images; all tile ops run on GPU.
    """
    stride = patch_size - patch_overlap
    gauss  = (_gpu_gaussian_kernel(patch_size, device) if patch_blend
              else torch.ones(patch_size, patch_size, device=device))

    loader = DataLoader(
        RawImageDataset(image_paths),
        batch_size      = 1,           # one image at a time into GPU memory
        shuffle         = False,
        num_workers     = num_workers,
        collate_fn      = _collate_raw,
        pin_memory      = False,       # numpy arrays — pin_memory N/A
        prefetch_factor = 2 if num_workers > 0 else None,
        persistent_workers = (num_workers > 0),
    )

    results = [None] * len(image_paths)

    for batch in tqdm(loader, desc="Images"):
        img_np, img_idx = batch[0]      # unwrap collate list + batch-of-1

        # Move raw image to GPU as CHW uint8
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).to(device)

        pred_mask = _infer_image_gpu(
            model, img_tensor, device,
            patch_size, stride, gauss, tile_batch_size, threshold,
        )

        detections = detect_bacilli(pred_mask, min_area)
        summary    = detection_summary(detections)
        overlay    = create_overlay_with_count(img_np, pred_mask, detections)

        results[img_idx] = {
            "image":      img_np,
            "mask":       pred_mask,
            "overlay":    overlay,
            "detections": detections,
            "summary":    summary,
        }

    return results


# ---------------------------------------------------------------------------
# Single-image patched inference  (--image CLI / standalone)
# ---------------------------------------------------------------------------

def infer_single_patched(
        model: torch.nn.Module,
        image_path: str,
        device: torch.device,
        patch_size: int      = 512,
        patch_overlap: int   = 64,
        patch_blend: bool    = True,
        tile_batch_size: int = 8,
        threshold: float     = 0.5,
        min_area: int        = 10,
) -> dict:
    results = infer_folder_patched(
        model, [image_path], device,
        patch_size      = patch_size,
        patch_overlap   = patch_overlap,
        patch_blend     = patch_blend,
        tile_batch_size = tile_batch_size,
        num_workers     = 0,
        threshold       = threshold,
        min_area        = min_area,
    )
    return results[0]


# ---------------------------------------------------------------------------
# Plain resize inference  (fallback when use_patching: false)
# ---------------------------------------------------------------------------

def get_inference_transform(image_size: int = 512) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def infer_single(
        model: torch.nn.Module,
        image_path: str,
        device: torch.device,
        image_size: int  = 512,
        threshold: float = 0.5,
        min_area: int    = 10,
) -> dict:
    image  = read_image(image_path)
    orig_h, orig_w = image.shape[:2]

    inp = get_inference_transform(image_size)(image=image)["image"] \
              .unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        with autocast("cuda", enabled=device.type == "cuda"):
            logits = model(inp)
            logits = F.interpolate(logits, size=(image_size, image_size),
                                   mode="bilinear", align_corners=False)
        pred_mask = (torch.softmax(logits, dim=1)[0, 1] > threshold) \
                        .cpu().numpy().astype(np.uint8)

    if pred_mask.shape != (orig_h, orig_w):
        pred_mask = cv2.resize(pred_mask, (orig_w, orig_h),
                               interpolation=cv2.INTER_NEAREST)

    detections = detect_bacilli(pred_mask, min_area)
    summary    = detection_summary(detections)
    overlay    = create_overlay_with_count(image, pred_mask, detections)
    return {"image": image, "mask": pred_mask, "overlay": overlay,
            "detections": detections, "summary": summary}


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

def infer_image(model, image_path, device, cfg) -> dict:
    """
    Unified dispatcher for single-image inference.
 
    FIX: reads patching config from top-level keys (where segformer_config.yaml
    places them) with fallback to cfg['inference'] for backwards compat.
    Also passes connectivity from postprocess config to detect_bacilli.
    """
    post_cfg = cfg.get("postprocess", {})
 
    # Read patching params from top level first, fallback to inference section
    inf_section = cfg.get("inference", {})
    def _get(key, default):
        return cfg.get(key, inf_section.get(key, default))
 
    use_patching    = _get("use_patching",    True)
    patch_size      = _get("patch_size",      512)
    patch_overlap   = _get("patch_overlap",   64)
    patch_blend     = _get("patch_blend",     True)
    tile_batch_size = _get("tile_batch_size", 8)
 
    conf_threshold  = post_cfg.get("conf_threshold", 0.5)
    min_area        = post_cfg.get("min_area",        10)
    connectivity    = post_cfg.get("connectivity",     2)
 
    if use_patching:
        return infer_single_patched(
            model           = model,
            image_path      = image_path,
            device          = device,
            patch_size      = patch_size,
            patch_overlap   = patch_overlap,
            patch_blend     = patch_blend,
            tile_batch_size = tile_batch_size,
            threshold       = conf_threshold,
            min_area        = min_area,
            connectivity    = connectivity,
        )
    else:
        return infer_single(
            model       = model,
            image_path  = image_path,
            device      = device,
            image_size  = cfg["data"].get("image_size", 512),
            threshold   = conf_threshold,
            min_area    = min_area,
            connectivity= connectivity,
        )
 
 
def infer_folder(cfg, checkpoint_path, folder_path, output_dir=None):
    """
    Folder-level inference dispatcher.
 
    FIX: reads patching config from top-level keys and passes
    connectivity from postprocess config to detect_bacilli.
    """
    logging.basicConfig(level=logging.INFO)
    device = get_device()
 
    model_cfg = cfg["model"]
    model = build_segformer(
        variant     = model_cfg.get("variant", "b4"),
        num_classes = model_cfg.get("num_classes", 2),
    )
    load_checkpoint(checkpoint_path, model, device=device)
    model = model.to(device)
    model.eval()
 
    output_dir  = output_dir or cfg.get(
        "inference", {}).get("output_dir", "outputs/segformer")
    mask_dir    = os.path.join(output_dir, "masks")
    overlay_dir = os.path.join(output_dir, "overlays")
    os.makedirs(mask_dir,    exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)
 
    image_files = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg', '.tif'))
    ])
    if not image_files:
        logger.warning(f"No images found in {folder_path}")
        return []
 
    image_paths = [os.path.join(folder_path, f) for f in image_files]
 
    post_cfg     = cfg.get("postprocess", {})
    inf_section  = cfg.get("inference",   {})
 
    # Read patching params from top level first, fallback to inference section
    def _get(key, default):
        return cfg.get(key, inf_section.get(key, default))
 
    use_patching    = _get("use_patching",    True)
    patch_size      = _get("patch_size",      512)
    patch_overlap   = _get("patch_overlap",   64)
    patch_blend     = _get("patch_blend",     True)
    tile_batch_size = _get("tile_batch_size", 8)
    num_workers     = _get("num_workers",     4)
 
    conf_threshold  = post_cfg.get("conf_threshold", 0.5)
    min_area        = post_cfg.get("min_area",        10)
    connectivity    = post_cfg.get("connectivity",     2)
 
    mode_str = (
        f"patching  patch={patch_size}  overlap={patch_overlap}  "
        f"tile_batch={tile_batch_size}  num_workers={num_workers}"
        if use_patching else "resize"
    )
    logger.info(f"Processing {len(image_files)} images | mode: {mode_str}")
 
    t0 = time.time()
 
    if use_patching:
        results_list = infer_folder_patched(
            model           = model,
            image_paths     = image_paths,
            device          = device,
            patch_size      = patch_size,
            patch_overlap   = patch_overlap,
            patch_blend     = patch_blend,
            tile_batch_size = tile_batch_size,
            num_workers     = num_workers,
            threshold       = conf_threshold,
            min_area        = min_area,
            connectivity    = connectivity,
        )
    else:
        results_list = [
            infer_single(
                model, p, device,
                image_size   = cfg["data"].get("image_size", 512),
                threshold    = conf_threshold,
                min_area     = min_area,
                connectivity = connectivity,
            )
            for p in tqdm(image_paths, desc="SegFormer Inference (resize)")
        ]
 
    elapsed = time.time() - t0
    logger.info(f"Done — {len(image_files)} images in {elapsed:.1f}s "
                f"({elapsed / len(image_files):.2f}s/image)")
# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SegFormer B4 Inference")
    parser.add_argument("--config",     type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",  type=str)
    group.add_argument("--folder", type=str)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.image:
        logging.basicConfig(level=logging.INFO)
        device    = get_device()
        model_cfg = cfg["model"]
        model = build_segformer(
            variant     = model_cfg.get("variant", "b4"),
            num_classes = model_cfg.get("num_classes", 2),
        )
        load_checkpoint(args.checkpoint, model, device=device)
        model = model.to(device)
        result = infer_image(model, args.image, device, cfg)
        print(f"Bacilli count : {result['summary']['count']}")
        print(f"Total area    : {result['summary']['total_area']}")
        print(f"Avg area      : {result['summary']['avg_area']:.1f}")
    else:
        infer_folder(cfg, args.checkpoint, args.folder, args.output_dir)


if __name__ == "__main__":
    main()