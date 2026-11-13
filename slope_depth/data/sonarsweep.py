from __future__ import annotations
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from torch.utils.data import Dataset
DATA_ROOT = Path('data/SonarSweep')
SPLITS = {'train_60': 'train_60.txt', 'val_20': 'val_20.txt', 'test_20': 'test_20.txt'}
CROP_HW = (68, 368)
FULL_HW = (480, 640)

def _read_matrix(path: Path, shape: tuple[int, int]) -> np.ndarray:
    value = np.genfromtxt(path).astype(np.float32)
    if value.size != shape[0] * shape[1]:
        raise ValueError(f'{path} does not contain a {shape[0]}x{shape[1]} matrix')
    return value.reshape(shape)

def list_path(root: Path, split: str, sample_list=None) -> Path:
    if sample_list is not None:
        return Path(sample_list).expanduser().resolve()
    if Path(split).name != split or split in {'.', '..', ''}:
        raise ValueError('split must be a plain list name; use sample_list for explicit paths')
    return root / SPLITS.get(split, split if split.endswith('.txt') else split + '.txt')

def _scene_paths(root: Path, split: str, sample_list: str | Path | None=None) -> list[Path]:
    source = list_path(root, split, sample_list)
    names = [line.strip() for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    paths = [Path(name) if Path(name).is_absolute() else root / name for name in names]
    missing = [str(path) for path in paths if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f'split contains missing scene: {missing[0]}')
    if sample_list is not None or split not in SPLITS:
        for path in paths:
            path.resolve().relative_to(root)
        if len(set((path.resolve() for path in paths))) != len(paths):
            raise ValueError('sample list contains duplicate scenes')
    return paths

class SonarSweepDataset(Dataset):
    """SonarSweep data loader for the SASP crop/full-RGB input contract."""

    def __init__(self, root: str | Path=DATA_ROOT, split: str='train_60', *, sample_list: str | Path | None=None, load_targets: bool=True) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.load_targets = load_targets
        self.scenes = _scene_paths(self.root, split, sample_list)

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, index: int) -> dict:
        scene = self.scenes[index]
        crop_bgr = cv2.imread(str(scene / 'cropped_cam_right.png'), cv2.IMREAD_COLOR)
        full_bgr = cv2.imread(str(scene / 'cam_right.png'), cv2.IMREAD_COLOR)
        if crop_bgr is None or full_bgr is None:
            raise FileNotFoundError(f'camera image missing in {scene}')
        crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        full = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2RGB)
        if crop.shape[:2] != CROP_HW:
            crop = cv2.resize(crop, (CROP_HW[1], CROP_HW[0]), interpolation=cv2.INTER_LINEAR)
        if full.shape[:2] != FULL_HW:
            full = cv2.resize(full, (FULL_HW[1], FULL_HW[0]), interpolation=cv2.INTER_LINEAR)
        gray = imageio.imread(scene / 'enhanced_gray_cam_right.png').astype(np.float32)
        if gray.shape != CROP_HW:
            gray = cv2.resize(gray, (CROP_HW[1], CROP_HW[0]), interpolation=cv2.INTER_LINEAR)
        sonar = imageio.imread(scene / 'sonar_rect_denoise.png').astype(np.float32)
        if sonar.ndim == 3:
            sonar = sonar[..., 0]
        depth = np.load(scene / 'cropped_depth_right.npy').astype(np.float32) if self.load_targets else np.zeros(CROP_HW, dtype=np.float32)
        if depth.shape != CROP_HW:
            depth = cv2.resize(depth, (CROP_HW[1], CROP_HW[0]), interpolation=cv2.INTER_NEAREST)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        valid = depth > 0
        valid[:4] = False
        valid[-4:] = False
        valid[:, :20] = False
        valid[:, -20:] = False
        k_crop = _read_matrix(scene / 'cropped_cam_intrinsic.txt', (3, 3))
        k_full = _read_matrix(scene / 'cam_intrinsic.txt', (3, 3))
        transform = _read_matrix(scene / 'T_camright2sonar.txt', (4, 4))
        sonar_intrinsic = np.genfromtxt(scene / 'sonar_intrinsic.txt').astype(np.float32)
        if sonar_intrinsic.size < 4:
            raise ValueError(f'invalid sonar_intrinsic.txt in {scene}')
        x1 = round(float(k_full[0, 2] - k_crop[0, 2]))
        y1 = round(float(k_full[1, 2] - k_crop[1, 2]))
        result = {'scene_id': str(scene.relative_to(self.root)), 'rgb_crop': torch.from_numpy(crop.transpose(2, 0, 1).copy()).float().div(255), 'rgb_full': torch.from_numpy(full.transpose(2, 0, 1).copy()).float().div(255), 'gray_crop': torch.from_numpy(gray.copy()).float().div(255).unsqueeze(0), 'sonar': torch.from_numpy(sonar.copy()).float().div(255).unsqueeze(0), 'depth': torch.from_numpy(depth.copy()).float().unsqueeze(0), 'valid_mask': torch.from_numpy(valid.copy()).bool().unsqueeze(0), 'K_crop': torch.from_numpy(k_crop), 'T_cam_from_sonar': torch.from_numpy(transform), 'range_max_m': torch.tensor(float(sonar_intrinsic[0]), dtype=torch.float32), 'hfov_deg': torch.tensor(float(sonar_intrinsic[3]), dtype=torch.float32), 'hfov_rad': torch.deg2rad(torch.tensor(float(sonar_intrinsic[3]), dtype=torch.float32)), 'vfov_rad': torch.deg2rad(torch.tensor(12.0, dtype=torch.float32)), 'crop_box_xyxy': torch.tensor([x1, y1, x1 + CROP_HW[1], y1 + CROP_HW[0]], dtype=torch.float32)}
        return result

def collate_samples(samples: list[dict]) -> dict:
    return {key: [sample[key] for sample in samples] if key == 'scene_id' else torch.stack([sample[key] for sample in samples]) for key in samples[0]}
