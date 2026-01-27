import cv2
import numpy as np
import torch
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms

class FourChannelImageFolder(ImageFolder):
    """
    Custom ImageFolder for loading images with configurable channels.
    """
    # Add ppnet_config to the constructor
    def __init__(self, root, ppnet_config, transform=None):
        super().__init__(root, transform=transform)
        self.ppnet_config = ppnet_config # Store the config

    def __getitem__(self, index):
        path, target = self.samples[index]
        # Use the stored config
        if self.ppnet_config.input_channels < 4:
            # Read BGR images using cv2
            img = cv2.imread(path, cv2.IMREAD_COLOR if self.ppnet_config.input_channels == 3 else cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise RuntimeError(f"Failed to load image: {path}")
            if img.ndim == 2:
                img = img[np.newaxis, ...]
            elif img.ndim == 3:
                img = np.transpose(img, (2, 0, 1))
            img = img.astype(np.float32) / 255.0
            img = torch.from_numpy(img)
            if self.transform is not None:
                img = self.transform(img)
            return img, target
        else:
            # Load image with all channels (including alpha/mask)
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise RuntimeError(f"Failed to load image: {path}")
            img = img.astype(np.float32) / 255.0
            if img.ndim == 2:
                img = img[np.newaxis, ...]
            elif img.ndim == 3:
                img = np.transpose(img, (2, 0, 1))
            img = torch.from_numpy(img)
            if self.transform is not None:
                img = self.transform(img)
            return img, target

class RGBTransform:
    """
    A callable class to normalize the first 3 channels (RGB) of a 4-channel image tensor.
    """
    def __init__(self, ppnet_config):
        self.mean = ppnet_config.mean
        self.std = ppnet_config.std

    def __call__(self, x):
        """
        Assumes x is a torch.Tensor of shape (4, H, W).
        """
        mean_tensor = torch.tensor(self.mean, dtype=x.dtype, device=x.device).view(3, 1, 1)
        std_tensor = torch.tensor(self.std, dtype=x.dtype, device=x.device).view(3, 1, 1)
        x_rgb = (x[:3] - mean_tensor) / std_tensor
        # Concatenate the mask channel unchanged
        x_out = torch.cat([x_rgb, x[3:].clone()], dim=0)
        return x_out

# =============================================================================
# PREPROCESSING FUNCTIONS
# =============================================================================

class PreprocessInput:
    """
    A callable class to normalize a batch of images before feeding them to the model.
    """
    def __init__(self, ppnet_config):
        self.input_channels = ppnet_config.input_channels
        self.mean = ppnet_config.mean
        self.std = ppnet_config.std

    def preprocess(self, x):
        """
        Assumes x is a torch.Tensor of shape (batch, 4, H, W).
        """

        mean_tensor = torch.tensor(self.mean[:3], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        std_tensor = torch.tensor(self.std[:3], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        x_rgb = (x[:, :3] - mean_tensor) / std_tensor
        x_out = torch.cat([x_rgb, x[:, 3:4].clone()], dim=1)
        return x_out
    def unpreprocess(self, x):
        """
        Reverses the preprocessing on a torch.Tensor of shape (4, H, W).
        """
        mean_tensor = torch.tensor(self.mean[:3], dtype=x.dtype, device=x.device).view(3, 1, 1)
        std_tensor = torch.tensor(self.std[:3], dtype=x.dtype, device=x.device).view(3, 1, 1)
        x_rgb = x[:3] * std_tensor + mean_tensor
        x_out = torch.cat([x_rgb, x[3:4].clone()], 0)
        return x_out
