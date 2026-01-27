import math
import sys
 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

def compute_layer_rf_info(layer_filter_size, layer_stride, layer_padding, previous_layer_rf_info):
    """
    Computes the receptive field information for the output of a specific layer,
    given the receptive field information of the previous layer.

    Args:
        layer_filter_size (int): The size of the kernel/filter (k).
        layer_stride (int): The stride used in the layer (s).
        layer_padding (str or int): The padding used ('SAME', 'VALID', or an integer value).
        previous_layer_rf_info (list): A list containing [n_in, j_in, r_in, start_in] where:
            n_in: Input feature map size.
            j_in: Jump/stride relative to the input image (cumulative stride).
            r_in: Receptive field size of the input feature.
            start_in: Center coordinate of the first feature (top-left) in the input map.

    Returns:
        list: Updated receptive field info [n_out, j_out, r_out, start_out].
    """
    n_in, j_in, r_in, start_in = previous_layer_rf_info

    # Calculate output size (n_out) and padding (pad) based on padding type
    if isinstance(layer_padding, str):
        if layer_padding == 'SAME':
            n_out = math.ceil(float(n_in) / float(layer_stride))
            if (n_in % layer_stride == 0):
                pad = max(layer_filter_size - layer_stride, 0)
            else:
                pad = max(layer_filter_size - (n_in % layer_stride), 0)
        elif layer_padding == 'VALID':
            n_out = math.ceil(float(n_in - layer_filter_size + 1) / float(layer_stride))
            pad = 0
    else:
        pad = layer_padding * 2
        n_out = math.floor((n_in - layer_filter_size + pad)/layer_stride) + 1

    # pL is padding on the left/top side
    pL = math.floor(pad/2)
    # Update jump (j_out): distance between two adjacent features in the output map
    j_out = j_in * layer_stride
    # Update receptive field size (r_out): standard expansion formula r_in + (k-1)*j_in
    r_out = r_in + (layer_filter_size - 1)*j_in
    # Update start coordinate (start_out): center of the first feature in the output map
    start_out = start_in + ((layer_filter_size - 1)/2 - pL)*j_in

    return [n_out, j_out, r_out, start_out]

def compute_rf_protoL_at_spatial_location(img_size, height_index, width_index, protoL_rf_info):
    """
    Computes the pixel coordinates of the receptive field in the original image
    corresponding to a specific location in the prototype layer's feature map.

    Args:
        img_size (int): The size of the original input image.
        height_index (int): The row index in the feature map.
        width_index (int): The column index in the feature map.
        protoL_rf_info (list): The receptive field info [n, j, r, start] for the prototype layer.

    Returns:
        list: [rf_start_height_index, rf_end_height_index, rf_start_width_index, rf_end_width_index]
              representing the bounding box of the receptive field in the original image.
    """
    n, j, r, start = protoL_rf_info

    # Calculate the center of the receptive field in the original image coordinates
    center_h = start + (height_index * j)
    center_w = start + (width_index * j)

    # Calculate bounding box indices, ensuring they are within image boundaries
    rf_start_height_index = max(int(center_h - (r/2)), 0)
    rf_end_height_index = min(int(center_h + (r/2)), img_size)
    rf_start_width_index = max(int(center_w - (r/2)), 0)
    rf_end_width_index = min(int(center_w + (r/2)), img_size)

    return [rf_start_height_index, rf_end_height_index, rf_start_width_index, rf_end_width_index]

def compute_rf_prototype(img_size, prototype_patch_index, protoL_rf_info):
    """
    Wrapper function to compute the receptive field coordinates for a specific prototype patch.

    Args:
        img_size (int): The size of the original input image.
        prototype_patch_index (list/tuple): Contains [img_index, height_index, width_index].
        protoL_rf_info (list): The receptive field info for the prototype layer.

    Returns:
        list: [img_index, rf_y_start, rf_y_end, rf_x_start, rf_x_end].
    """
    img_index = prototype_patch_index[0]
    height_index = prototype_patch_index[1]
    width_index = prototype_patch_index[2]

    rf_indices = compute_rf_protoL_at_spatial_location(img_size, height_index, width_index, protoL_rf_info)
    return [img_index, rf_indices[0], rf_indices[1], rf_indices[2], rf_indices[3]]

def compute_proto_layer_rf_info_v2(img_size, layer_filter_sizes, layer_strides, layer_paddings, prototype_kernel_size):
    """
    Computes the receptive field information for the prototype layer by propagating
    RF info through the network backbone layers.

    Args:
        img_size (int): The size of the input image.
        layer_filter_sizes (list): List of kernel sizes for each layer in the backbone.
        layer_strides (list): List of strides for each layer in the backbone.
        layer_paddings (list): List of paddings for each layer in the backbone.
        prototype_kernel_size (int): The kernel size of the prototype layer itself.

    Returns:
        list: The receptive field info [n, j, r, start] for the prototype layer.
    """
    # Initialize RF info for the input image:
    # n = img_size, j = 1 (pixel distance), r = 1 (pixel size), start = 0.5 (center of first pixel)
    rf_info = [img_size, 1, 1, 0.5]

    for i, _ in enumerate(layer_filter_sizes):
        filter_size = layer_filter_sizes[i]
        stride_size = layer_strides[i]
        padding_size = layer_paddings[i]

        rf_info = compute_layer_rf_info(filter_size, stride_size, padding_size, rf_info)

    # Apply the prototype layer (treated as a convolution with VALID padding)
    proto_layer_rf_info = compute_layer_rf_info(prototype_kernel_size, 1, 'VALID', rf_info)
    return proto_layer_rf_info



