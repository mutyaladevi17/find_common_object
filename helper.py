import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import sys
import re
import cv2
 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()
class EnvironmentSetup:
    """
    Manages the runtime environment configuration, specifically regarding
    hardware acceleration (GPU vs CPU) and dependent hyperparameters.
    """
    def __init__(self, ppnet_config):
        self.config = ppnet_config

    def get_device(self):
        """
        Determines the available computational device.

        Checks if CUDA is available. If so, returns a CUDA device and prints GPU info.
        If not, returns a CPU device and reduces batch sizes in the configuration
        to prevent memory issues or excessive slowness on the CPU.

        Returns:
            torch.device: The selected device object.
        """
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ppnetLOGGER.info(f"Using device: {device}")
        if device.type == 'cuda':
            ppnetLOGGER.info(f"GPU: {torch.cuda.get_device_name(0)}")
            ppnetLOGGER.info(f"CUDA version: {torch.version.cuda}")
        else:
            ppnetLOGGER.info("CUDA not available. Training will be slower on CPU.")
            # Reduce batch sizes to ensure the CPU can handle the load
            self.config.train_batch_size = min(self.config.train_batch_size, 256)
            self.config.test_batch_size = min(self.config.test_batch_size, 256)
            self.config.train_push_batch_size = min(self.config.train_push_batch_size, 256)
            ppnetLOGGER.info(f"Adjusted batch sizes for CPU: {self.config.train_batch_size}")
        return device

def get_device(PPNetConfig):
    """
    Wrapper function to initialize the environment setup and retrieve the device.
    """
    setup = EnvironmentSetup(PPNetConfig)
    return setup.get_device()

def makedir(path):
    """
    Creates a directory at the specified path if it does not already exist.
    """
    if not os.path.exists(path):
        os.makedirs(path)

def list_of_distances(X, Y):
    """
    Computes the squared Euclidean distance between every vector in X and every vector in Y.

    Args:
        X: Tensor of shape (N, D)
        Y: Tensor of shape (M, D)

    Returns:
        Tensor of shape (N, M) containing squared distances.
    """
    return torch.sum((torch.unsqueeze(X, dim=2) - torch.unsqueeze(Y.t(), dim=0)) ** 2, dim=1)

def natural_key(filename):
    """
    Key function for sorting strings containing numbers in natural order
    (e.g., 1, 2, 10 instead of 1, 10, 2).
    """
    match = re.search(r'(\d+)', filename)
    return int(match.group(1)) if match else -1


def find_high_activation_crop(activation_map, featuremap_size, patch_size, orig_img_size):
    """
    Identifies the bounding box in the original image corresponding to the
    highest activation in the feature map.

    Args:
        activation_map: 2D numpy array of activation values.
        featuremap_size: Dimensions (H, W) of the feature map.
        patch_size: Dimensions (h, w) of the prototype patch.
        orig_img_size: Dimensions (H, W) of the original input image.

    Returns:
        tuple: (y0, y1, x0, x1) coordinates of the crop in the original image.
    """
    # Locate the indices of the maximum value in the activation map
    max_coords = np.unravel_index(np.argmax(activation_map), activation_map.shape)
    i, j = max_coords

    # print(f"Max activation at feature map coords: (i={i}, j={j})")

    fmap_h, fmap_w = featuremap_size
    patch_h, patch_w = patch_size
    img_h, img_w = orig_img_size

    # Calculate the scaling factor to map feature map pixels to original image pixels
    cell_h = img_h / fmap_h
    cell_w = img_w / fmap_w

    # Calculate top-left coordinate in original image space
    x0 = j * cell_w
    y0 = i * cell_h

    # Calculate bottom-right coordinate based on patch size
    x1 = x0 + patch_w * cell_w
    y1 = y0 + patch_h * cell_h

    # print(f"Bounding box in original image: (x0={x0}, y0={y0}, x1={x1}, y1={y1}), (width={x1 - x0}, height={y1 - y0})")

    return int(y0), int(y1), int(x0), int(x1)

# ...existing code...

def Image_fraction_to_featuremap_patch_size(
        patch_fraction_height: float,
        patch_fraction_width: float,
        layer: int,
        layer_to_featuremap: dict,
    ) -> tuple[int, int]:
    """
    Convert a patch size specified as a fraction of the original image size
    into the corresponding patch size in feature map coordinates for a given number of cnn layers.

    Args:
        patch_fraction_height: Fraction of the original image height (e.g., 0.2 => 0.2 * 250)
        patch_fraction_width: Fraction of the original image width.
        layer: Layer index whose feature map size is used (key in layer_to_featuremap).
        layer_to_featuremap: Dict mapping layer index -> feature map size (H or W),
                             e.g. {0:250, 1:125, 2:62, 3:30, 4:14, 5:7}.
        orig_img_size: (H, W) of the original input image.

    Returns:
        (patch_h_fmap, patch_w_fmap): Patch size in feature map cells (integers).
    """
    if layer not in layer_to_featuremap:
        raise ValueError(f"Layer {layer} not found in layer_to_featuremap.")


    orig_img_size = (layer_to_featuremap['0'], layer_to_featuremap['0'])
    fmap_h = fmap_w = layer_to_featuremap[layer]
    img_h, img_w = orig_img_size

    # desired patch size in original pixels
    patch_h_orig = patch_fraction_height * img_h
    patch_w_orig = patch_fraction_width * img_w

    # size of one feature-map cell in original pixels
    cell_h = img_h / fmap_h
    cell_w = img_w / fmap_w

    # convert to feature-map cells
    patch_h_fmap = patch_h_orig / cell_h  # = patch_fraction * fmap_h
    patch_w_fmap = patch_w_orig / cell_w  # = patch_fraction * fmap_w

    # round to nearest integer number of cells
    return int(round(patch_h_fmap)), int(round(patch_w_fmap))

def imsave_with_bbox(fname, img_rgb, bbox_height_start, bbox_height_end,
                     bbox_width_start, bbox_width_end, color=(255, 0, 0)):
    """
    Draws a bounding box on an RGB image and saves it to a file.

    Args:
        fname: Path to save the image.
        img_rgb: Input image in RGB format (values 0-1).
        bbox_height_start: Top Y coordinate.
        bbox_height_end: Bottom Y coordinate.
        bbox_width_start: Left X coordinate.
        bbox_width_end: Right X coordinate.
        color: RGB tuple for the bounding box color.
    """
    img_bgr_uint8 = cv2.cvtColor(np.uint8(255*img_rgb), cv2.COLOR_RGB2BGR)
    cv2.rectangle(img_bgr_uint8, (bbox_width_start, bbox_height_start),
                  (bbox_width_end-1, bbox_height_end-1), color, thickness=2)
    img_rgb_uint8 = img_bgr_uint8[...,::-1]
    img_rgb_float = np.float32(img_rgb_uint8) / 255
    plt.imsave(fname, img_rgb_float)

def save_prototype_original_img_with_bbox(fname, epoch, index, prototype_info, img_dir, color=(255, 0, 0), overlay_mask=False):
    """
    Loads the original source image for a prototype, optionally overlays a mask,
    draws the prototype's bounding box, and saves the result.

    Handles 4-channel images where the 4th channel is a segmentation mask.
    """
    try:
        img_path = os.path.join(img_dir, f'epoch-{epoch}', f'prototype-img-original{index}.png')
        p_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)  # Read with all channels
        if p_img is not None:
            if p_img.ndim == 3 and p_img.shape[2] == 4:
                # Separate RGB channels and the mask channel
                rgb_img = p_img[..., :3]
                mask = p_img[..., 3]
                if overlay_mask:
                    # Create a red overlay where the mask is present
                    overlay = rgb_img.copy()
                    overlay[mask > 0] = [255, 0, 0]
                    alpha = 0.5
                    rgb_img = cv2.addWeighted(rgb_img.astype(np.uint8), 1-alpha, overlay.astype(np.uint8), alpha, 0)
            else:
                rgb_img = p_img if p_img.ndim == 3 else np.stack([p_img]*3, axis=-1)

            # Extract bounding box coordinates from prototype info
            bbox_height_start = int(prototype_info[index][1])
            bbox_height_end = int(prototype_info[index][2])
            bbox_width_start = int(prototype_info[index][3])
            bbox_width_end = int(prototype_info[index][4])

            # Draw the rectangle
            cv2.rectangle(rgb_img, (bbox_width_start, bbox_height_start),
                          (bbox_width_end-1, bbox_height_end-1), color, thickness=2)

            # Convert BGR to RGB and normalize for saving
            p_img_rgb = rgb_img[...,::-1]
            p_img_rgb = np.float32(p_img_rgb) / 255
            plt.imsave(fname, p_img_rgb)
        else:
            ppnetLOGGER.warning(f"Warning: Could not load prototype image for index {index}")
    except Exception as e:
        ppnetLOGGER.error(f"Error saving prototype with bbox: {e}")


def create_logger(log_filename, display=True):
    """
    Creates a logging function that appends text to a file.

    Returns:
        tuple: (logger_function, close_function)
    """
    f = open(log_filename, 'a')
    counter = [0]

    def logger(text):
    # if display:
    #    ppnetLOGGER.info(text)
        f.write(text + '\n')
        counter[0] += 1
        # Force flush to disk every 10 entries
        if counter[0] % 10 == 0:
            f.flush()
            os.fsync(f.fileno())

    return logger, f.close

def save_model_w_condition(model, model_dir, model_name, accu, target_accu, log=ppnetLOGGER.info):
    """
    Saves the model to disk if the current accuracy exceeds the target accuracy.
    """
    if accu > target_accu:
        log(f'\tabove {target_accu * 100:.2f}%')
        model_save_dir = os.path.join(model_dir, 'saved_models')
        if not os.path.exists(model_save_dir):
            makedir(model_save_dir)
        torch.save(obj=model, f=os.path.join(model_save_dir, f'{model_name}{accu:.4f}.pth'))
