import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import torch
import torch.nn.functional as F
import os
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import shutil
import cv2
import matplotlib.image as mpimg
import re
import pandas as pd
import time
import sys
 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

from .helper import get_device, imsave_with_bbox, find_high_activation_crop, makedir, natural_key
from .image_preprocessing import FourChannelImageFolder, RGBTransform, PreprocessInput

class Postprocessor:
    def __init__(self, ppnet_multi, results_dir, postp_loader, ppnet_config= None, epoch = None, device = None):
        """
        Initializes the Postprocessor to analyze the trained ProtoPNet model.

        Args:
            ppnet_multi: The trained ProtoPNet model.
            results_dir: Base directory for saving results.
            ppnet_config: Configuration object containing model and data parameters.
            epoch: The epoch number corresponding to the model state.
            device: Torch device (CPU or CUDA).
        """
        self.ppnet_multi = ppnet_multi
        self.PPNetConfig = ppnet_config
        self.epoch = epoch
        if device is not None:
            self.device = device
        else:
            self.device = get_device(self.PPNetConfig)

        self.model_module = self.ppnet_multi.module if hasattr(self.ppnet_multi, 'module') else self.ppnet_multi

        # Initialize dataloader and output directory - Original (unnormalized) loader
        self.loader = postp_loader #self._create_dataloader()
        self.dataset = self.loader.dataset

        # Preprocess helper (implements normalization)
        self.preprocess = PreprocessInput(self.PPNetConfig)

        # Normalized view over the same loader
        # self.normalized_postp = self._normalized_loader()

        self.all_epoch_dir = os.path.join(results_dir, f'All-epoch-{epoch}' )
        if not os.path.exists(self.all_epoch_dir):
            makedir(self.all_epoch_dir)

    def _normalized_loader(self):
        """Generator that yields (normalized_images, labels) from self.loader."""
        for images, labels in self.loader:
            # images are assumed unnormalized [0,1] tensors from postp_loader
            images = images.to(self.device)
            images_norm = self.preprocess.preprocess(images)
            yield images_norm, labels.to(self.device)

    def _create_dataloader(self):
        """
        Creates a DataLoader for the post-processing dataset.
        Handles both standard RGB and 4-channel images based on configuration.
        """
        if self.PPNetConfig.input_channels < 4:
            normalize = transforms.Normalize(mean=self.PPNetConfig.mean, std=self.PPNetConfig.std)
            dataset = datasets.ImageFolder(
                self.PPNetConfig.postp_dir,
                transforms.Compose([
                    transforms.Resize(size=(self.PPNetConfig.img_size, self.PPNetConfig.img_size)),
                    transforms.ToTensor(),
                    normalize,
                ]))
        else:
            dataset = FourChannelImageFolder(
                self.PPNetConfig.postp_dir,
                ppnet_config=self.PPNetConfig,
                transform=RGBTransform(self.PPNetConfig)
            )
        return torch.utils.data.DataLoader(
            dataset, batch_size=self.PPNetConfig.train_batch_size, shuffle=False, num_workers=4, pin_memory=False)

    def plot_l2_min_distribution(self):
        """
        Analyzes and plots the distribution of minimum L2 distances between images and prototypes.
        Separates the analysis for Class 0 (Defects) and Class 1 (Non-targets).
        Generates histograms and KDE plots for each prototype.
        """
        self.ppnet_multi.eval()

        c_0 = 0
        c_1 = 0
        all_proto_distances_targets = []
        all_proto_distances_nontargets = []
        with torch.no_grad():
            for images, labels in self._normalized_loader():
                mask_0 = (labels == 0)
                mask_1 = (labels == 1)
                c_0 += mask_0.sum().item()
                c_1 += mask_1.sum().item()
                images = images.to(self.device)
                distances = self.model_module.prototype_distances(images)
                min_distances = -F.max_pool2d(-distances, kernel_size=(distances.size()[2], distances.size()[3]))
                min_distances = min_distances.view(-1, self.model_module.num_prototypes)
                if mask_0.sum() > 0:
                    all_proto_distances_targets.append(min_distances[mask_0].cpu().numpy())
                if mask_1.sum() > 0:
                    all_proto_distances_nontargets.append(min_distances[mask_1].cpu().numpy())

        if not all_proto_distances_targets and not all_proto_distances_nontargets:
            ppnetLOGGER.info("No class 0 or class 1 samples found.")
            return

        if all_proto_distances_targets:
            all_proto_distances_targets = np.concatenate(all_proto_distances_targets, axis=0)
        else:
            all_proto_distances_targets = np.empty((0, self.model_module.num_prototypes))
        if all_proto_distances_nontargets:
            all_proto_distances_nontargets = np.concatenate(all_proto_distances_nontargets, axis=0)
        else:
            all_proto_distances_nontargets = np.empty((0, self.model_module.num_prototypes))

        num_prototypes = self.model_module.num_prototypes
        bins = np.arange(0, 5, 0.05)

        fig, axes = plt.subplots(nrows=1, ncols=num_prototypes, figsize=(15,7))
        axes = axes.flatten()

        for i in range(num_prototypes):
            max_y = 0
            # Histogram and KDE for class 0
            if all_proto_distances_targets.shape[0] > 0:
                hist_0, bins_0 = np.histogram(
                    all_proto_distances_targets[:, i], bins=bins, range=(0,5)
                )
                norm_hist_0 = hist_0/c_0
                ppnetLOGGER.debug(f'Prototype {i} Class 0:')
                ppnetLOGGER.debug(f'Histogram = {norm_hist_0}')
                ppnetLOGGER.debug(f'C0 = {c_0}')
                axes[i].bar(bins_0[:-1], norm_hist_0, width=(bins_0[1] - bins_0[0]), color='blue', alpha=0.5, label='Defects')
                kde_0 = gaussian_kde(all_proto_distances_targets[:, i])
                x_0 = np.linspace(0,5, 200)
                kde_0_vals = kde_0(x_0) * (bins[1] - bins[0])
                axes[i].plot(x_0, kde_0_vals, color='blue', lw=2)
                max_y = max(max_y, norm_hist_0.max(), kde_0_vals.max())
            # Histogram and KDE for class 1
            if all_proto_distances_nontargets.shape[0] > 0:
                hist_1, bins_1 = np.histogram(
                    all_proto_distances_nontargets[:, i], bins=bins, range=(0,5)
                )
                norm_hist_1 = hist_1/ c_1
                ppnetLOGGER.debug(f'Prototype {i} Class 1:')
                ppnetLOGGER.debug(f'Histogram = {norm_hist_1}')
                ppnetLOGGER.debug(f'C1 = {c_1}')
                axes[i].bar(bins_1[:-1], norm_hist_1, width=(bins_1[1] - bins_1[0]), color='red', alpha=0.5, label='Non-targets')
                kde_1 = gaussian_kde(all_proto_distances_nontargets[:, i])
                x_1 = np.linspace(0,5, 200)
                kde_1_vals = kde_1(x_1) * (bins[1] - bins[0])
                axes[i].plot(x_1, kde_1_vals, color='red', lw=2)
                max_y = max(max_y, norm_hist_1.max(), kde_1_vals.max())
            axes[i].set_title(f'Prototype {i}')
            axes[i].set_xlabel('Min L2 Distance')
            axes[i].set_ylabel('Normalized Frequency')
            axes[i].set_xlim(-0.5,5)
            axes[i].set_ylim(0, max_y * 1.1 if max_y > 0 else 1)  # Add 10% headroom
            axes[i].grid(True, linewidth=0.5)
            axes[i].legend()

        # Hide unused subplots
        for j in range(num_prototypes, len(axes)):
            axes[j].axis('off')

        plt.tight_layout()
        plt.suptitle('Distribution of Minimum L2 Distances per Prototype (Class 0 vs Class 1)', fontsize=12, y=1.02)
        # Save the figure to the specified directory
        save_path = os.path.join(self.all_epoch_dir, 'l2_min_distribution.png')
        plt.savefig(save_path)
        plt.close() # Close the figure to free up memory

    def save_activated_prototype_heatmaps(self, coverage_scores):
        """
        Generates and saves heatmaps for images where specific prototypes are highly activated.
        Only processes prototypes that have a coverage score of 1 for a given image.

        Args:
            coverage_scores: Matrix indicating which prototypes cover which images.
        """
        self.ppnet_multi.eval()
        n_prototypes = self.model_module.num_prototypes
        protoL_rf_info = self.model_module.proto_layer_rf_info
        coverage_heatmaps_path = os.path.join(self.all_epoch_dir, 'coverage_heatmaps')

        if os.path.exists(coverage_heatmaps_path):
            shutil.rmtree(coverage_heatmaps_path)
            ppnetLOGGER.info(f"Deleted existing directory: {coverage_heatmaps_path}")
        else:
            makedir(coverage_heatmaps_path)

        # Create output directories for each prototype
        for i in range(n_prototypes):
            os.makedirs(os.path.join(coverage_heatmaps_path, f'prototype_{i}'), exist_ok=True)

        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(self._normalized_loader()):
                images = images.to(self.device)
                batch_size = images.size(0)
                _, proto_dist_torch = self.model_module.push_forward(images)
                proto_dist = proto_dist_torch.cpu().numpy()  # shape: (B, P, H, W)

                for img_idx in range(batch_size):
                    for proto_idx in range(n_prototypes):
                        if coverage_scores[batch_idx * batch_size + img_idx, proto_idx] == 1:
                            # Compute activation heatmap and bounding box
                            distance_map = proto_dist[img_idx, proto_idx]
                            img_size = images.size(2)
                            prototype_shape = self.model_module.prototype_shape
                            proto_h = prototype_shape[2]
                            proto_w = prototype_shape[3]
                            max_dist = prototype_shape[1]
                            if self.model_module.prototype_activation_function == 'log':
                                act_img = np.log((distance_map  + 1) / (distance_map  + self.model_module.epsilon))
                            elif self.model_module.prototype_activation_function == 'linear':
                                act_img = max_dist - distance_map

                            upsampled_act_pattern = cv2.resize(act_img, dsize=(img_size, img_size), interpolation=cv2.INTER_NEAREST)
                            rescaled_act_pattern = (upsampled_act_pattern - np.amin(upsampled_act_pattern)) / np.amax(upsampled_act_pattern)
                            heatmap = cv2.applyColorMap(np.uint8(255 * rescaled_act_pattern), cv2.COLORMAP_JET)
                            heatmap = np.float32(heatmap) / 255
                            heatmap = heatmap[..., ::-1]  # Convert BGR to RGB

                            patch_size = (proto_h, proto_w)
                            featuremap_size = ((act_img.shape[0] + patch_size[0]) - 1, (act_img.shape[1] + patch_size[1]) - 1)
                            proto_bound_j = find_high_activation_crop(act_img, featuremap_size, patch_size, upsampled_act_pattern.shape)

                            # Overlay heatmap on original image
                            unpreprocessed_img = PreprocessInput(self.PPNetConfig).unpreprocess(images[img_idx])
                            original_img = unpreprocessed_img[:3,:,:].cpu().numpy()
                            original_img = np.transpose(original_img, (1, 2, 0))
                            original_img = np.clip(original_img, 0.0, 1.0)
                            # original_img = original_img[..., ::-1]  # Convert RGB to BGR

                            overlayed_img = 0.5 * original_img + 0.3 * heatmap

                            # Save the overlayed image
                            output_path = os.path.join(coverage_heatmaps_path, f'prototype_{proto_idx}', f'dist_{np.amin(distance_map[proto_idx]):.4f}_image_{img_idx}.png')

                            imsave_with_bbox(
                                fname=output_path,
                                img_rgb=original_img,
                                bbox_height_start=proto_bound_j[0],
                                bbox_height_end=proto_bound_j[1],
                                bbox_width_start=proto_bound_j[2],
                                bbox_width_end=proto_bound_j[3],
                                color=(0, 255, 0)
                            )

    def coverage_score(self, distance_threshold=1):
        """
        Calculates coverage scores for prototypes based on L2 distance.
        A prototype 'covers' an image if the minimum L2 distance is below the threshold.

        Args:
            distance_threshold: Maximum L2 distance to consider a match.

        Returns:
            coverage_scores: Binary matrix (Images x Prototypes) for correct class matches.
            coverage_scores2: Binary matrix (Images x Prototypes) for incorrect class matches.
            labels: Array of ground truth labels for the images.
        """
        self.ppnet_multi.eval()
        n_prototypes = self.model_module.num_prototypes
        # Get prototype to class mapping
        proto_class_identity = self.model_module.prototype_class_identity.detach().cpu().numpy()  # shape: (num_prototypes, num_classes)
        proto_class = np.argmax(proto_class_identity, axis=1)  # shape: (num_prototypes,)

        all_scores = []
        all_scores2 = []
        all_labels = []

        with torch.no_grad():
            for images, labels in self._normalized_loader():
                images = images.to(self.device)
                labels_np = labels.cpu().numpy()
                # Get prototype distances: (batch_size, num_prototypes, H, W)
                _, proto_dist_torch = self.model_module.push_forward(images)
                proto_dist = proto_dist_torch.cpu().numpy()  # shape: (B, P, H, W)
                batch_size = proto_dist.shape[0]
                scores = np.zeros((batch_size, n_prototypes), dtype=np.float32)
                scores2 = np.zeros((batch_size, n_prototypes), dtype=np.float32)
                # For each image in batch
                for i in range(batch_size):
                    # Flatten spatial dims, get (P, H*W)
                    dist_flat = proto_dist[i].reshape(n_prototypes, -1)
                    # Find the minimum distance for each prototype
                    min_per_proto = dist_flat.min(axis=1)  # shape: (P,)
                    for pi in range(n_prototypes):
                        if min_per_proto[pi] <= distance_threshold:
                            if proto_class[pi] == labels_np[i]:
                                scores[i, pi] = 1.0
                            else:
                                scores2[i, pi] = 1.0
                all_scores.append(scores)
                all_scores2.append(scores2)
                all_labels.append(labels_np)
        coverage_scores = np.concatenate(all_scores, axis=0)
        coverage_scores2 = np.concatenate(all_scores2, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        self.save_activated_prototype_heatmaps(coverage_scores)
        return coverage_scores, coverage_scores2, labels

    def analyse_prototype_coverage(self):
        """
        Analyzes and visualizes how well each prototype covers its target class vs other classes.
        Computes coverage rates and saves a summary visualization.

        Returns:
            proto_coverage: Coverage rates for Defect class.
            proto_coverage2: Coverage rates for Randomly selected points class.
        """
        # Compute coverage scores
        coverage_scores, coverage_scores2, labels = self.coverage_score(distance_threshold=1)
        n_prototypes = coverage_scores.shape[1]
        n_classes = len(self.dataset.classes)
        prototypes_per_class = n_prototypes

        # Aggregate per class or overall
        class_totals = np.zeros(n_classes, dtype=np.int32)
        proto_sums = np.zeros(n_prototypes, dtype=np.float32)
        proto_sums2 = np.zeros(n_prototypes, dtype=np.float32)
        for i in range(n_classes):
            idx = np.where(labels == i)[0]
            class_totals[i] = len(idx)
            start = i * prototypes_per_class
            end = (i+1) * prototypes_per_class
            if len(idx) > 0:
                # Correct-class prototypes
                proto_sums[start:end] = coverage_scores[idx, start:end].sum(axis=0)
                # Wrong-class prototypes: sum over all prototypes not in [start:end]
                wrong_proto_idx = np.concatenate([np.arange(0, start), np.arange(end, n_prototypes)])
                proto_sums2[wrong_proto_idx] += coverage_scores2[idx][:, wrong_proto_idx].sum(axis=0)
        proto_coverage = np.zeros(prototypes_per_class, dtype=np.float32)
        proto_coverage2 = np.zeros(prototypes_per_class, dtype=np.float32)
        start =  0
        end = (1) * prototypes_per_class
        if class_totals[0] > 0:
            proto_coverage[start:end] = proto_sums[start:end] / class_totals[0]
            if class_totals[1] > 0:
                proto_coverage2[start:end] = proto_sums2[start:end] / class_totals[1]
        else:
            proto_coverage[start:end] = 0.0
            proto_coverage2[start:end] = 0.0
        # Print results
        ppnetLOGGER.info(f"Class 0 ({self.dataset.classes[0]}):")
        for j in range(prototypes_per_class):
            proto_idx =  j
            ppnetLOGGER.info(
                f"  Prototype {proto_idx}: same-class coverage {proto_coverage[proto_idx]:.4f} | "
                f"wrong-class coverage {proto_coverage2[proto_idx]:.4f}"
            )

        # Find prototype images directory
        all_epoch_dir = self.all_epoch_dir
        results_dir = os.path.dirname(all_epoch_dir)
        prototypes_in_epoch_dir = os.path.join(results_dir, 'trash', f'epoch-{self.epoch}')

        try:
            prototype_files = [f for f in os.listdir(prototypes_in_epoch_dir) if f.startswith('prototype-img-high_act_patch_in_original_img')]
            prototype_files.sort(key=natural_key)

            # Create subplots: one row, 'prototypes_per_class' columns
            fig, axes = plt.subplots(1, prototypes_per_class, figsize=(prototypes_per_class * 4, 5))
            if prototypes_per_class == 1: # Ensure axes is always a list
                axes = [axes]

            for i in range(prototypes_per_class):
                ax = axes[i]
                # Turn off axis ticks and labels, but keep the frame
                ax.set_xticks([])
                ax.set_yticks([])

                # Add a thin black border
                for spine in ax.spines.values():
                    spine.set_edgecolor('black')
                    spine.set_linewidth(1.0)

                if i < len(prototype_files):
                    # Load and display the prototype image
                    img_path = os.path.join(prototypes_in_epoch_dir, prototype_files[i])
                    img = mpimg.imread(img_path)
                    ax.imshow(img)
                    # Set the title with coverage scores
                    title = f'Defect Coverage: {proto_coverage[i]:.4f}\nRandom Sample Coverage: {proto_coverage2[i]:.4f}'
                    ax.set_title(title, fontsize=12)
                else:
                    ax.set_title("Image not found")

            # Adjust layout to add space between plots
            plt.subplots_adjust(wspace=0.3)

        except FileNotFoundError:
            ppnetLOGGER.warning(
                f"Warning: Prototype image directory not found at {prototypes_in_epoch_dir}. "
                "Skipping coverage plot."
            )
            fig, ax = plt.subplots() # Create a dummy figure to avoid errors on save
            ax.text(0.5, 0.5, 'Prototype images not found.', ha='center', va='center')

        save_path = os.path.join(self.all_epoch_dir, 'prototype_coverage.png')
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
        plt.close()

        return proto_coverage, proto_coverage2

    def compute_prototype_pairwise_distances(self, margin=1):
        """
        Computes pairwise L2 distances between all prototype vectors.
        Visualizes the distances in a table, highlighting those below a margin.

        Args:
            margin: Threshold below which distances are highlighted (indicating similarity).
        """
        prototype_vectors = self.model_module.prototype_vectors.detach().cpu()
        num_prototypes = prototype_vectors.shape[0]
        distances = torch.zeros((num_prototypes, num_prototypes))

        for i in range(num_prototypes):
            x = prototype_vectors[i].unsqueeze(0)
            ones = torch.ones_like(prototype_vectors)
            x2_patch_sum = torch.nn.functional.conv2d(x ** 2, weight=ones)
            p2 = prototype_vectors ** 2
            p2 = torch.sum(p2, dim=(1, 2, 3))
            p2_reshape = p2.view(-1, 1, 1)
            xp = torch.nn.functional.conv2d(x, weight=prototype_vectors)
            intermediate_result = -2 * xp + p2_reshape
            dists = torch.nn.functional.relu(x2_patch_sum + intermediate_result)
            distances[i, :] = dists.view(-1)

        df = pd.DataFrame(
            distances.numpy(),
            columns=[f'proto_{j}' for j in range(num_prototypes)],
            index=[f'proto_{i}' for i in range(num_prototypes)]
        )

        fig, ax = plt.subplots(figsize=(1+num_prototypes, 1+num_prototypes // 2))
        ax.axis('off')
        tbl = ax.table(cellText=df.round(4).values,
                    rowLabels=df.index,
                    colLabels=df.columns,
                    cellLoc='center',
                    loc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        tbl.scale(1.5, 1.5)

        # Highlight cells with value < margin
        for (i, j), val in np.ndenumerate(df.values):
            cell = tbl[i + 1, j]  # +1 because row 0 is header
            if val < margin:
                cell.set_facecolor('#fff59d')  # light yellow

        save_path = os.path.join(self.all_epoch_dir, 'prototype_pairwise_distances.png')
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
        plt.close()

    def prototype_nearest_images(self):
        """
        Visualizes each prototype alongside its nearest training images.
        Reads pre-generated nearest image files and compiles them into a grid.
        """
        all_epoch_dir = self.all_epoch_dir
        results_dir = os.path.dirname(all_epoch_dir)
        prototypes_in_epoch_dir = os.path.join(results_dir, 'trash', f'epoch-{self.epoch}')

        prototype_images = [f for f in os.listdir(prototypes_in_epoch_dir) if f.startswith('prototype-img-original_with_self_act_img')]
        if not prototype_images:
            ppnetLOGGER.info("No prototype image files found!")
            return

        nearest_files = os.path.join(all_epoch_dir, 'nearest', 'nearest_postp')

        num_prototypes = len(prototype_images)
        num_nearest = 0
        nearest_images_list = []

        # Gather nearest images for each prototype
        for i in range(num_prototypes):
            proto_img_name = prototype_images[i]
            proto_idx = (proto_img_name.split('img')[2]).split('.png')[0]
            nearest_dir = os.path.join(nearest_files, proto_idx)
            nearest_images = [f for f in os.listdir(nearest_dir) if f.startswith('nearest') and f.endswith('_fulloriginal.png')]
            nearest_images.sort(key=natural_key)
            nearest_images_list.append([os.path.join(nearest_dir, img) for img in nearest_images])
            if len(nearest_images) > num_nearest:
                num_nearest = len(nearest_images)

        # Plot grid: +1 column for prototype image
        fig, axes = plt.subplots(num_prototypes, num_nearest, figsize=(num_nearest, num_prototypes+0.4))
        plt.subplots_adjust(wspace=0.2, hspace=0.2)

        for i in range(num_prototypes):
            # First column: prototype image
            if num_prototypes > 1:
                ax = axes[i, 0]
            else:
                ax = axes[0] if num_nearest > 1 else axes

            ax.axis('off')
            proto_img_path = os.path.join(prototypes_in_epoch_dir, prototype_images[i])
            proto_img = mpimg.imread(proto_img_path)
            ax.imshow(proto_img)
            ax.set_title(f'Prototype_{i}', fontsize=8)
            # Remaining columns: nearest images (skip the first nearest image)
            for j in range(1, num_nearest):
                ax = axes[i, j] if num_prototypes > 1 else axes[j]
                ax.axis('off')
                if j < len(nearest_images_list[i]):
                    img_path = nearest_images_list[i][j]
                    img = mpimg.imread(img_path)
                    ax.imshow(img)
                    # Extract title from filename: nearest-1_dist--0.0000_original_with_heatmap.png
                    match = re.search(r'nearest-\d+_dist-(-?\d+\.\d+)_fulloriginal', os.path.basename(img_path))
                    title = match.group(1) if match else ""
                    ax.set_title(title, fontsize=8)

        plt.savefig(os.path.join(self.all_epoch_dir, f'nearest_prototypes_{self.epoch}.png'), dpi=300, bbox_inches='tight')
        plt.close()

def complete_postprocessing(ppnet_multi, results_dir, postp_loader, ppnet_config= None, epoch = None, device = None):
    """
    Executes the full post-processing pipeline.

    Steps:
    1. Initialize Postprocessor.
    2. Plot L2 distance distributions.
    3. Analyze prototype coverage and save heatmaps.
    4. Compute pairwise prototype distances.
    5. Visualize nearest images for each prototype.
    """
    start_time  = time.time()
    postprocessor = Postprocessor(ppnet_multi, results_dir, postp_loader, ppnet_config, epoch, device)
    postprocessor.plot_l2_min_distribution()
    postprocessor.analyse_prototype_coverage()
    postprocessor.compute_prototype_pairwise_distances(margin=ppnet_config.postp_l2_margin)
    postprocessor.prototype_nearest_images()
    end_time = time.time()
    duration = end_time - start_time
    ppnetLOGGER.info(f'Postprocessing step at epoch {epoch} completed in {duration:.2f} seconds.')

