import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import cv2
import heapq
import sys
 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

from .helper import get_device, makedir, imsave_with_bbox, find_high_activation_crop
from .image_preprocessing import FourChannelImageFolder, PreprocessInput, RGBTransform
from .receptive_field import compute_rf_prototype


def analyze_model(ppnet_multi, results_dir, postp_loader, ppnet_config= None, epoch = None, device = None):
    """
    Performs analysis on the trained ProtoPNet model by finding and visualizing
    the nearest patches to each prototype across training, testing, and post-processing datasets.

    Args:
        ppnet_multi (nn.Module): The trained ProtoPNet model (potentially wrapped in DataParallel).
        results_dir (str): Base directory to save analysis images.
        ppnet_config (object, optional): Configuration object.
        epoch (int, optional): Current epoch number for directory naming.
        device (torch.device, optional): Device to run the analysis on.
    """
    if device is None:
        device = get_device(ppnet_config)

    preprocess_input_function = PreprocessInput(ppnet_config)

    root_dir_for_saving_postp_images = os.path.join(results_dir, f'All-epoch-{epoch}', 'nearest', 'nearest_postp')

    ppnetLOGGER.info(f"Analysis results will be saved in:\nPostp: {root_dir_for_saving_postp_images}")

    ppnetLOGGER.info("Running global analysis...")

    # Analyze post-processing set
    find_k_nearest_patches_to_prototypes(postp_loader, ppnet_multi, k=ppnet_config.k_nearest,
                                        preprocess_input_function=preprocess_input_function,
                                        full_save=True, root_dir_for_saving_images=root_dir_for_saving_postp_images,
                                        device=device, ppnet_config=ppnet_config)

    ppnetLOGGER.info(f"Nearest patches analysis completed! Results saved in: {results_dir}")

class ImagePatch:
    """
    Data structure to hold information about an image patch that strongly activates a prototype.

    Attributes:
        patch (numpy.ndarray): The cropped image patch.
        label (int): The class label of the image.
        distance (float): The distance between the patch and the prototype in feature space.
        negative_distance (float): Negative distance used for max-heap sorting.
        original_img (numpy.ndarray): The full original image (RGB).
        act_pattern (numpy.ndarray): The activation map/pattern for the prototype on this image.
        patch_indices (list): Indices [h_start, h_end, w_start, w_end] of the patch in the image.
        activation (float): Calculated activation value derived from the distance.
    """
    def __init__(self, patch, label, distance, original_img=None, act_pattern=None, patch_indices=None, prototype_activation_function = 'log', epsilon = 1e-4, max_dist = 0):
        self.patch = patch
        self.label = label
        self.distance = distance
        self.negative_distance = -distance
        self.original_img = original_img[..., :3]  # Ensure RGB format
        self.act_pattern = act_pattern
        self.patch_indices = patch_indices

        # Compute activation score based on the distance metric used
        if prototype_activation_function == 'log':
            self.activation = np.log((distance + 1) / (distance + epsilon))
        elif prototype_activation_function == 'linear':
            self.activation = max_dist - distance
        else:
            self.activation = -distance

    def __lt__(self, other):
        # Comparison for heap operations (based on negative distance to keep closest items)
        return self.negative_distance < other.negative_distance


def _find_k_nearest_patches(dataloader, prototype_network_parallel, k, preprocess_input_function, full_save, device, ppnet_config):
    """
    Iterates through the dataset to find the k patches with the smallest distance to each prototype.

    Args:
        dataloader (DataLoader): The dataset loader.
        prototype_network_parallel (nn.Module): The model.
        k (int): Number of nearest patches to retrieve per prototype.
        preprocess_input_function (object): Function to preprocess input images.
        full_save (bool): If True, saves full patch details; otherwise just distance/label.
        device (torch.device): Computation device.
        ppnet_config (object): Configuration object.

    Returns:
        list: A list of heaps (one per prototype), where each heap contains the top-k ImagePatch objects.
    """
    model_module = prototype_network_parallel.module if hasattr(prototype_network_parallel, 'module') else prototype_network_parallel
    n_prototypes = model_module.num_prototypes
    max_dist = ppnet_config.max_dist
    protoL_rf_info = model_module.proto_layer_rf_info

    # Initialize a heap for each prototype to store top-k patches
    heaps = [[] for _ in range(n_prototypes)]

    for idx, (search_batch_input, search_y) in enumerate(dataloader):
        if preprocess_input_function is not None:
            search_batch = preprocess_input_function.preprocess(search_batch_input)
        else:
            search_batch = search_batch_input

        with torch.no_grad():
            search_batch = search_batch.to(device)
            # push_forward returns the prototype distances for the batch
            protoL_input_torch, proto_dist_torch = model_module.push_forward(search_batch)

        proto_dist_ = np.copy(proto_dist_torch.detach().cpu().numpy())

        # Iterate over each image in the batch
        for img_idx, distance_map in enumerate(proto_dist_):
            # Iterate over each prototype
            for j in range(n_prototypes):
                # Find the minimum distance (closest patch) in this image for prototype j
                closest_patch_distance_to_prototype_j = np.amin(distance_map[j])

                if full_save:
                    # Locate the patch in the feature map
                    closest_patch_indices_in_distance_map_j = list(np.unravel_index(np.argmin(distance_map[j], axis=None), distance_map[j].shape))
                    closest_patch_indices_in_distance_map_j = [0] + closest_patch_indices_in_distance_map_j

                    # Map feature map indices back to input image coordinates (receptive field)
                    closest_patch_indices_in_img = compute_rf_prototype(search_batch.size(2), closest_patch_indices_in_distance_map_j, protoL_rf_info)

                    # Extract the patch from the original input
                    closest_patch = search_batch_input[img_idx, :, closest_patch_indices_in_img[1]:closest_patch_indices_in_img[2], closest_patch_indices_in_img[3]:closest_patch_indices_in_img[4]]
                    closest_patch = closest_patch.numpy()
                    closest_patch = np.transpose(closest_patch, (1, 2, 0))

                    original_img = search_batch_input[img_idx].numpy()
                    original_img = np.transpose(original_img, (1, 2, 0))

                    # Calculate activation pattern for visualization
                    if model_module.prototype_activation_function == 'log':
                        act_pattern = np.log((distance_map[j] + 1)/(distance_map[j] + model_module.epsilon))
                    elif model_module.prototype_activation_function == 'linear':
                        act_pattern = max_dist - distance_map[j]
                    else:
                        act_pattern = None

                    patch_indices = closest_patch_indices_in_img[1:5]

                    closest_patch_obj = ImagePatch(patch=closest_patch, label=search_y[img_idx],
                                                  distance=closest_patch_distance_to_prototype_j,
                                                  original_img=original_img, act_pattern=act_pattern,
                                                  patch_indices=patch_indices, prototype_activation_function=model_module.prototype_activation_function,
                                                  epsilon=model_module.epsilon, max_dist=max_dist)
                else:
                    closest_patch_obj = ImagePatch(None, search_y[img_idx], closest_patch_distance_to_prototype_j)

                # Maintain the heap of size k
                if len(heaps[j]) < k:
                    heapq.heappush(heaps[j], closest_patch_obj)
                else:
                    heapq.heappushpop(heaps[j], closest_patch_obj)
    return heaps


def _save_prototype_images(root_dir_for_saving_images, heaps, n_prototypes, ppnet_config):
    """
    Generates and saves visualization images for the nearest patches of each prototype.

    Saves:
    1. Original image with heatmap overlay and bounding box.
    2. Original image with bounding box.
    3. Cropped patch from the original image.
    4. Class labels associated with the patches.

    Args:
        root_dir_for_saving_images (str): Directory to save output.
        heaps (list): List of heaps containing ImagePatch objects.
        n_prototypes (int): Total number of prototypes.
        ppnet_config (object): Configuration object.
    """
    for proto_idx in range(n_prototypes):
        # Sort heap to get patches in order of closeness (descending activation / ascending distance)
        heaps[proto_idx].sort()
        heaps[proto_idx] = heaps[proto_idx][::-1]

        dir_for_saving_images = os.path.join(root_dir_for_saving_images, str(proto_idx))
        if not os.path.exists(dir_for_saving_images):
            makedir(dir_for_saving_images)

        proto_rf_boxes = np.full(shape=[n_prototypes, 5], fill_value=-1)
        proto_bound_boxes = np.full(shape=[n_prototypes, 5], fill_value=-1)

        for i, patch in enumerate(heaps[proto_idx]):
            if patch.act_pattern is not None:
                # Upsample activation pattern to original image size
                img_size = patch.original_img.shape[0]
                upsampled_act_pattern = cv2.resize(patch.act_pattern, dsize=(img_size, img_size), interpolation=cv2.INTER_NEAREST)

                # Determine bounding box for high activation region
                patch_size = (ppnet_config.prototype_shape[2], ppnet_config.prototype_shape[3])
                featuremap_size = ((patch.act_pattern.shape[0] + patch_size[0]) - 1, (patch.act_pattern.shape[1] + patch_size[1]) - 1)
                proto_bound_j = find_high_activation_crop(patch.act_pattern, featuremap_size, patch_size, upsampled_act_pattern.shape)

                proto_bound_boxes[proto_idx, 0] = proto_rf_boxes[proto_idx, 0]
                proto_bound_boxes[proto_idx, 1:5] = proto_bound_j

                # Create heatmap overlay
                rescaled_act_pattern = upsampled_act_pattern - np.amin(upsampled_act_pattern)
                rescaled_act_pattern = rescaled_act_pattern / np.amax(rescaled_act_pattern)
                heatmap = cv2.applyColorMap(np.uint8(255*rescaled_act_pattern), cv2.COLORMAP_JET)
                heatmap = np.float32(heatmap) / 255
                heatmap = heatmap[...,::-1] # Convert BGR to RGB
                overlayed_original_img = 0.5 * patch.original_img + 0.3 * heatmap

                # Save image with heatmap and bounding box
                imsave_with_bbox(
                    fname=os.path.join(dir_for_saving_images, f'nearest-{i+1}_dist-{patch.distance:.4f}_original_with_heatmap.png'),
                    img_rgb=overlayed_original_img,
                    bbox_height_start=proto_bound_j[0],
                    bbox_height_end=proto_bound_j[1],
                    bbox_width_start=proto_bound_j[2],
                    bbox_width_end=proto_bound_j[3],
                    color=(255, 0, 0)
                )

                # Save original image with bounding box
                imsave_with_bbox(
                    fname=os.path.join(dir_for_saving_images, f'nearest-{i+1}_dist-{patch.distance:.4f}_fulloriginal.png'),
                    img_rgb=patch.original_img,
                    bbox_height_start=proto_bound_j[0],
                    bbox_height_end=proto_bound_j[1],
                    bbox_width_start=proto_bound_j[2],
                    bbox_width_end=proto_bound_j[3],
                    color=(255, 0, 0)
                )

                # Save the specific crop (receptive field) with a margin
                img_with_bbox = (patch.original_img * 255).astype(np.uint8).copy()
                cv2.rectangle(img_with_bbox,
                                (proto_bound_j[2], proto_bound_j[0]),
                                (proto_bound_j[3], proto_bound_j[1]),
                                (255, 0, 0), 1)

                h_start = max(0, proto_bound_j[0] - 20)
                h_end = min(img_with_bbox.shape[0], proto_bound_j[1] + 20)
                w_start = max(0, proto_bound_j[2] - 20)
                w_end = min(img_with_bbox.shape[1], proto_bound_j[3] + 20)

                proto_img_with_box_j = img_with_bbox[h_start:h_end, w_start:w_end, :]
                plt.imsave(os.path.join(dir_for_saving_images, f'nearest-{i+1}_dist-{patch.distance:.4f}_original.png'),
                            proto_img_with_box_j)

        # Save class labels for the top patches
        labels = np.array([patch.label for patch in heaps[proto_idx]])
        np.save(os.path.join(dir_for_saving_images, 'class_id.npy'), labels)


def find_k_nearest_patches_to_prototypes(dataloader, prototype_network_parallel, k=5,
                                        preprocess_input_function=None, full_save=True,
                                        root_dir_for_saving_images='./nearest', log=ppnetLOGGER.info, device=None, ppnet_config=None):
    """
    Main driver function to find and save the k nearest patches for all prototypes.

    Args:
        dataloader (DataLoader): Dataset to search.
        prototype_network_parallel (nn.Module): The model.
        k (int): Number of nearest patches to find.
        preprocess_input_function (object): Preprocessing function.
        full_save (bool): Whether to save full visualizations.
        root_dir_for_saving_images (str): Output directory.
        log (function): Logging function.
        device (torch.device): Device.
        ppnet_config (object): Config.

    Returns:
        numpy.ndarray: Array of labels for the nearest patches for all prototypes.
    """
    if device is None:
        device = get_device(ppnet_config)

    prototype_network_parallel.eval()
    log('Finding nearest patches to prototypes...')

    model_module = prototype_network_parallel.module if hasattr(prototype_network_parallel, 'module') else prototype_network_parallel
    n_prototypes = model_module.num_prototypes

    # Find the nearest patches
    heaps = _find_k_nearest_patches(dataloader, prototype_network_parallel, k, preprocess_input_function, full_save, device, ppnet_config)

    # Save visualizations if requested
    if full_save:
        _save_prototype_images(root_dir_for_saving_images, heaps, n_prototypes, ppnet_config)

    # Collect and save labels
    labels_all_prototype = np.array([[patch.label for patch in heaps[j]] for j in range(n_prototypes)])
    if full_save:
        np.save(os.path.join(root_dir_for_saving_images, 'full_class_id.npy'), labels_all_prototype)

    return labels_all_prototype
