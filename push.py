import time
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import torch
import cv2
import sys
 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

from .helper import get_device, makedir, imsave_with_bbox, find_high_activation_crop
from .receptive_field import compute_rf_prototype
from .image_preprocessing import PreprocessInput

def push_prototypes(dataloader, prototype_network_parallel, ppnet_config, class_specific=True,
                   preprocess_input_function=None, prototype_layer_stride=1,
                   root_dir_for_saving_prototypes=None, epoch_number=None,
                   prototype_img_filename_prefix=None,
                   prototype_self_act_filename_prefix=None,
                   proto_bound_boxes_filename_prefix=None,
                   save_prototype_class_identity=True, log=ppnetLOGGER.info, device=None, npy_save= False):
    """
    Projects the prototypes of the network onto the nearest latent representations
    found in the training dataset (dataloader). This ensures that every prototype
    corresponds to a real training patch.
    """
    if device is None:
        device = get_device(ppnet_config)

    prototype_network_parallel.eval()
    log('\tPrototype pushing started...')

    start = time.time()
    model_module = prototype_network_parallel.module if hasattr(prototype_network_parallel, 'module') else prototype_network_parallel
    prototype_shape = model_module.prototype_shape
    n_prototypes = model_module.num_prototypes

    # Initialize global variables to track the minimum distance found so far for each prototype
    # and the corresponding feature map patch.
    global_min_proto_dist = np.full(n_prototypes, np.inf)
    global_min_fmap_patches = np.zeros([n_prototypes, prototype_shape[1], prototype_shape[2], prototype_shape[3]])

    # Initialize arrays to store receptive field coordinates and bounding boxes for the prototypes.
    if save_prototype_class_identity:
        proto_rf_boxes = np.full(shape=[n_prototypes, 6], fill_value=-1)
        proto_bound_boxes = np.full(shape=[n_prototypes, 6], fill_value=-1)
    else:
        proto_rf_boxes = np.full(shape=[n_prototypes, 5], fill_value=-1)
        proto_bound_boxes = np.full(shape=[n_prototypes, 5], fill_value=-1)

    # Setup directories for saving prototype visualizations and data.
    if root_dir_for_saving_prototypes is not None:
        if epoch_number is not None:
            proto_epoch_dir = os.path.join(root_dir_for_saving_prototypes, 'trash', f'epoch-{epoch_number}')
            all_proto_epoch_dir = os.path.join(root_dir_for_saving_prototypes, f'All-epoch-{epoch_number}')
            makedir(proto_epoch_dir)
            makedir(all_proto_epoch_dir)
        else:
            proto_epoch_dir = root_dir_for_saving_prototypes
    else:
        proto_epoch_dir = None

    search_batch_size = dataloader.batch_size
    num_classes = model_module.num_classes

    preprocess_input_function = PreprocessInput(ppnet_config)

    # Iterate over the dataloader to find the nearest patches for each prototype.
    for push_iter, (search_batch_input, search_y) in enumerate(dataloader):
        start_index_of_search_batch = push_iter * search_batch_size

        update_prototypes_on_batch(
            search_batch_input, start_index_of_search_batch, prototype_network_parallel,
            global_min_proto_dist, global_min_fmap_patches, proto_rf_boxes, proto_bound_boxes,
            ppnet_config, class_specific, search_y, num_classes, preprocess_input_function,
            prototype_layer_stride, proto_epoch_dir, prototype_img_filename_prefix,
            prototype_self_act_filename_prefix, device, npy_save
        )

    # Save the bounding box coordinates and receptive field information to disk.
    if proto_epoch_dir is not None and proto_bound_boxes_filename_prefix is not None and npy_save:
        np.save(os.path.join(proto_epoch_dir, f'{proto_bound_boxes_filename_prefix}-receptive_field{epoch_number}.npy'), proto_rf_boxes)
        np.save(os.path.join(proto_epoch_dir, f'{proto_bound_boxes_filename_prefix}{epoch_number}.npy'), proto_bound_boxes)

    # Update the actual prototype vectors in the model with the nearest feature map patches found.
    log('\tExecuting prototype update...')
    prototype_update = np.reshape(global_min_fmap_patches, tuple(prototype_shape))
    model_module.prototype_vectors.data.copy_(torch.tensor(prototype_update, dtype=torch.float32).to(device))

    end = time.time()
    log(f'\tPrototype push time: \t{end - start:.3f} seconds')

def _save_prototype_grid_image(n_prototypes, proto_epoch_dir, all_proto_epoch_dir):
    """
    Collects individual prototype visualization images and stitches them into a single grid image.
    """
    if all_proto_epoch_dir is None or proto_epoch_dir is None:
        return

    ppnetLOGGER.info("Saving all prototype patches in a grid...")
    img_paths = []
    for j in range(n_prototypes):
        pattern = os.path.join(proto_epoch_dir, f'*high_act_patch_in_original_img{j}.png')
        files = glob.glob(pattern)
        img_paths.append(files[0] if files else None)

    imgs = [plt.imread(p) if p is not None else None for p in img_paths]
    img_shape = next((img.shape for img in imgs if img is not None), None)

    if img_shape is None:
        ppnetLOGGER.info("No prototype images found to create a grid.")
        return

    imgs = [img if img is not None else np.ones(img_shape) for img in imgs]

    space_size = 10
    blank_col = np.ones((img_shape[0], space_size, img_shape[2]))

    def add_col_space(img_list):
            if not img_list: return None
            spaced_row = img_list[0]
            for img in img_list[1:]:
                spaced_row = np.concatenate([spaced_row, blank_col, img], axis=1)
            return spaced_row

    # Concatenate all images horizontally
    grid = add_col_space(imgs)

    plt.imsave(os.path.join(all_proto_epoch_dir, 'all_high_act_patch_in_overlayed_img_grid.png'), grid, vmin=0.0, vmax=1.0)

def update_prototypes_on_batch(search_batch_input, start_index_of_search_batch,
                              prototype_network_parallel, global_min_proto_dist,
                              global_min_fmap_patches, proto_rf_boxes, proto_bound_boxes,
                              ppnet_config, class_specific=True, search_y=None, num_classes=None,
                              preprocess_input_function=None, prototype_layer_stride=1,
                              dir_for_saving_prototypes=None,
                              prototype_img_filename_prefix=None,
                              prototype_self_act_filename_prefix=None, device=None, npy_save= False):
    """
    Processes a single batch of images to find if any patch in the batch is closer to a prototype
    than the currently recorded global minimum distance. If so, updates the global minimums and
    saves visualization artifacts.
    """
    if device is None:
        device = get_device(ppnet_config)

    prototype_network_parallel.eval()

    if preprocess_input_function is not None:
        search_batch = preprocess_input_function.preprocess(search_batch_input)
    else:
        search_batch = search_batch_input

    # Compute prototype distances for the current batch.
    with torch.no_grad():
        search_batch = search_batch.to(device)
        model_module = prototype_network_parallel.module if hasattr(prototype_network_parallel, 'module') else prototype_network_parallel
        protoL_input_torch, proto_dist_torch = model_module.push_forward(search_batch)

    protoL_input_ = np.copy(protoL_input_torch.detach().cpu().numpy())
    proto_dist_ = np.copy(proto_dist_torch.detach().cpu().numpy())

    del protoL_input_torch, proto_dist_torch

    # If class_specific is True, map class labels to indices in the batch.
    if class_specific:
        class_to_img_index_dict = {key: [] for key in range(num_classes)}
        for img_index, img_y in enumerate(search_y):
            img_label = img_y.item()
            class_to_img_index_dict[img_label].append(img_index)

    prototype_shape = model_module.prototype_shape
    n_prototypes = prototype_shape[0]
    proto_h = prototype_shape[2]
    proto_w = prototype_shape[3]
    max_dist = ppnet_config.max_dist

    # Iterate through each prototype to check for updates.
    for j in range(n_prototypes):
        if class_specific:
            # Only consider images belonging to the prototype's assigned class.
            target_class = torch.argmax(model_module.prototype_class_identity[j]).item()
            if len(class_to_img_index_dict[target_class]) == 0:
                continue
            proto_dist_j = proto_dist_[class_to_img_index_dict[target_class]][:,j,:,:]
        else:
            proto_dist_j = proto_dist_[:,j,:,:]

        # Find the minimum distance in the current batch for prototype j.
        batch_min_proto_dist_j = np.amin(proto_dist_j)

        # If the batch minimum is smaller than the global minimum, update the prototype.
        if batch_min_proto_dist_j < global_min_proto_dist[j]:
            batch_argmin_proto_dist_j = list(np.unravel_index(np.argmin(proto_dist_j, axis=None), proto_dist_j.shape))

            if class_specific:
                batch_argmin_proto_dist_j[0] = class_to_img_index_dict[target_class][batch_argmin_proto_dist_j[0]]

            # Update global minimum distance and feature map patch.
            img_index_in_batch = batch_argmin_proto_dist_j[0]
            fmap_height_start_index = batch_argmin_proto_dist_j[1] * prototype_layer_stride
            fmap_height_end_index = fmap_height_start_index + proto_h
            fmap_width_start_index = batch_argmin_proto_dist_j[2] * prototype_layer_stride
            fmap_width_end_index = fmap_width_start_index + proto_w

            batch_min_fmap_patch_j = protoL_input_[img_index_in_batch, :, fmap_height_start_index:fmap_height_end_index, fmap_width_start_index:fmap_width_end_index]

            global_min_proto_dist[j] = batch_min_proto_dist_j
            global_min_fmap_patches[j] = batch_min_fmap_patch_j

            # Compute the receptive field coordinates on the original image.
            protoL_rf_info = model_module.proto_layer_rf_info
            rf_prototype_j = compute_rf_prototype(search_batch.size(2), batch_argmin_proto_dist_j, protoL_rf_info)

            # Retrieve the original image and handle channel configurations (e.g., 4 channels with mask).
            original_img_j = search_batch_input[rf_prototype_j[0]].numpy()
            original_img_j = np.transpose(original_img_j, (1, 2, 0))
            if original_img_j.shape[2] == 4:
                rgb_img_j = original_img_j[..., :3]
                mask_img_j = original_img_j[..., 3]
            else:
                rgb_img_j = original_img_j
                mask_img_j = None
            original_img_size = rgb_img_j.shape[0]

            # Store receptive field information.
            proto_rf_boxes[j, 0] = rf_prototype_j[0] + start_index_of_search_batch
            proto_rf_boxes[j, 1:5] = rf_prototype_j[1:5]
            if proto_rf_boxes.shape[1] == 6 and search_y is not None:
                proto_rf_boxes[j, 5] = search_y[rf_prototype_j[0]].item()

            # Compute activation map for visualization.
            proto_dist_img_j = proto_dist_[img_index_in_batch, j, :, :]
            if model_module.prototype_activation_function == 'log':
                proto_act_img_j = np.log((proto_dist_img_j + 1) / (proto_dist_img_j + model_module.epsilon))
            elif model_module.prototype_activation_function == 'linear':
                proto_act_img_j = max_dist - proto_dist_img_j

            upsampled_act_img_j = cv2.resize(proto_act_img_j, dsize=(original_img_size, original_img_size), interpolation=cv2.INTER_NEAREST)
            patch_size = (ppnet_config.prototype_shape[2], ppnet_config.prototype_shape[3])
            featuremap_size = ((proto_act_img_j.shape[0] + patch_size[0]) - 1, (proto_act_img_j.shape[1] + patch_size[1]) - 1)
            proto_bound_j = find_high_activation_crop(proto_act_img_j, featuremap_size, patch_size, upsampled_act_img_j.shape)

            # Store bounding box information.
            proto_bound_boxes[j, 0] = proto_rf_boxes[j, 0]
            proto_bound_boxes[j, 1:5] = proto_bound_j
            if proto_bound_boxes.shape[1] == 6 and search_y is not None:
                proto_bound_boxes[j, 5] = search_y[rf_prototype_j[0]].item()

            # Save visualization images if a directory is provided.
            if dir_for_saving_prototypes is not None:
                if prototype_self_act_filename_prefix is not None and npy_save:
                    np.save(os.path.join(dir_for_saving_prototypes, f'{prototype_self_act_filename_prefix}{j}.npy'), proto_act_img_j)

                if prototype_img_filename_prefix is not None:
                    # Save the original RGB image.
                    plt.imsave(os.path.join(dir_for_saving_prototypes, f'{prototype_img_filename_prefix}-original{j}.png'),
                               rgb_img_j, vmin=0.0, vmax=1.0)

                    # Create and save the activation heatmap overlay.
                    rescaled_act_img_j = upsampled_act_img_j - np.amin(upsampled_act_img_j)
                    rescaled_act_img_j = rescaled_act_img_j / np.amax(rescaled_act_img_j)
                    heatmap = cv2.applyColorMap(np.uint8(255*rescaled_act_img_j), cv2.COLORMAP_JET)
                    heatmap = np.float32(heatmap) / 255
                    heatmap = heatmap[...,::-1]
                    overlayed_original_img_j = 0.5 * rgb_img_j + 0.3 * heatmap
                    plt.imsave(os.path.join(dir_for_saving_prototypes, f'{prototype_img_filename_prefix}-fulloriginal_with_self_act{j}.png'),
                               overlayed_original_img_j, vmin=0.0, vmax=1.0)

                    # Save receptive field indices if necessary.
                    rf_img_j = rgb_img_j[rf_prototype_j[1]:rf_prototype_j[2], rf_prototype_j[3]:rf_prototype_j[4], :]
                    if rf_img_j.shape[0] != original_img_size or rf_img_j.shape[1] != original_img_size:
                        if npy_save:
                            np.save(os.path.join(dir_for_saving_prototypes, f'{prototype_img_filename_prefix}-receptive_field_indices{j}.npy'),
                               rf_prototype_j[1:5])

                    # Extract the receptive field from the overlayed image.
                    overlayed_rf_img_j = overlayed_original_img_j[rf_prototype_j[1]:rf_prototype_j[2], rf_prototype_j[3]:rf_prototype_j[4]]

                    # Save original image with bounding box around the high activation patch.
                    imsave_with_bbox(
                        fname=os.path.join(dir_for_saving_prototypes, f'{prototype_img_filename_prefix}-high_act_patch_in_original_img{j}.png'),
                        img_rgb=rgb_img_j,
                        bbox_height_start=proto_bound_j[0],
                        bbox_height_end=proto_bound_j[1],
                        bbox_width_start=proto_bound_j[2],
                        bbox_width_end=proto_bound_j[3],
                        color=(255, 0, 0)
                    )

                    # Save original image with bounding box around the receptive field.
                    imsave_with_bbox(
                        fname=os.path.join(dir_for_saving_prototypes, f'{prototype_img_filename_prefix}-receptive_field_in_original_img{j}.png'),
                        img_rgb=rgb_img_j,
                        bbox_height_start=rf_prototype_j[1],
                        bbox_height_end=rf_prototype_j[2],
                        bbox_width_start=rf_prototype_j[3],
                        bbox_width_end=rf_prototype_j[4],
                        color=(255, 0, 0)  # Red for receptive field
                    )

                    # Save overlayed image with bounding box around the high activation patch.
                    imsave_with_bbox(
                        fname=os.path.join(dir_for_saving_prototypes, f'{prototype_img_filename_prefix}-fulloriginal_with_self_act{j}.png'),
                        img_rgb=overlayed_original_img_j,
                        bbox_height_start=proto_bound_j[0],
                        bbox_height_end=proto_bound_j[1],
                        bbox_width_start=proto_bound_j[2],
                        bbox_width_end=proto_bound_j[3],
                        color=(255, 0, 0)
                    )

                    # Save the specific prototype patch with a margin and bounding box.
                    img_with_bbox = (rgb_img_j * 255).astype(np.uint8).copy()
                    cv2.rectangle(img_with_bbox,
                                  (proto_bound_j[2], proto_bound_j[0]),
                                  (proto_bound_j[3], proto_bound_j[1]),
                                  (255, 0, 0), 1)
                    # Calculate safe bounds with margin
                    h_start = max(0, proto_bound_j[0] - 20)
                    h_end = min(img_with_bbox.shape[0], proto_bound_j[1] + 20)
                    w_start = max(0, proto_bound_j[2] - 20)
                    w_end = min(img_with_bbox.shape[1], proto_bound_j[3] + 20)

                    proto_img_with_box_j = img_with_bbox[h_start:h_end, w_start:w_end, :]
                    plt.imsave(os.path.join(dir_for_saving_prototypes, f'{prototype_img_filename_prefix}-original_with_self_act_img{j}.png'),
                              proto_img_with_box_j)


