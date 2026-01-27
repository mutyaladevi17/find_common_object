
import torch
import time
import os
import matplotlib.pyplot as plt
import sys
 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

from .helper import get_device, list_of_distances, makedir

class TrainAndTest:
    """
    Handles the training and testing loops for the ProtoPNet model.
    Manages statistics, logging, and plotting of performance metrics.
    """
    def __init__(self, PPNetConfig):
        """
        Initialize the TrainAndTest object.

        Args:
            PPNetConfig: Configuration object containing model hyperparameters and paths.
        """
        self.PPNetConfig = PPNetConfig
        self.train_stats = {'cross_entropy': [], 'cluster': [], 'separation': [], 'c0_accu': [], 'accu': []}
        self.test_stats = {'cross_entropy': [], 'cluster': [], 'separation': [], 'c0_accu': [], 'accu': []}
        self.stats = {'train': self.train_stats, 'test': self.test_stats}
        self.plotter = _TrainingPlotter(self.PPNetConfig )

    def _train_or_test(self, model, dataloader, optimizer=None, class_specific=True,
                       coefs=None, log=ppnetLOGGER.info, device=None, stats_key=None, epoch=None):
        """
        Core function to perform a single epoch of training or testing.

        Args:
            model: The ProtoPNet model.
            dataloader: DataLoader for the dataset.
            optimizer: Optimizer for training (None for testing).
            class_specific: Boolean flag to enable class-specific costs (cluster/separation).
            coefs: Dictionary of coefficients for the loss function terms.
            log: Logging function (default: print).
            device: Computation device (CPU/GPU).
            stats_key: Key to access the stats dictionary ('train' or 'test').
            epoch: Current epoch number (optional).

        Returns:
            float: Overall accuracy for the epoch.
        """
        if device is None:
            device = get_device(self.PPNetConfig)
        is_train = optimizer is not None
        start = time.time()

        # Initialize counters and accumulators
        n_examples = 0
        n_correct = 0
        n_c0_examples = 0
        n_c0_correct = 0
        n_batches = 0
        total_cross_entropy = 0
        total_cluster_cost = 0
        total_separation_cost = 0
        total_avg_separation_cost = 0

        # Access the underlying module if wrapped in DataParallel
        model_module = model.module if hasattr(model, 'module') else model

        for i, (image, label) in enumerate(dataloader):
            input = image.to(device)
            target = label.to(device)

            # Enable gradients only during training
            grad_req = torch.enable_grad() if is_train else torch.no_grad()
            with grad_req:
                # Forward pass: retrieve output logits, prototype distances, and feature maps
                output, min_distances, features = model(input)

                # Calculate Cross Entropy Loss
                cross_entropy = torch.nn.functional.cross_entropy(output, label)
                total_cross_entropy += cross_entropy.item()

                # Identify indices for class 0 samples
                class0_indices = (label == 0).nonzero(as_tuple=True)[0]

                if class_specific:
                    max_dist = self.PPNetConfig.max_dist
                    min_dist = self.PPNetConfig.min_dist

                    # Create a mask to identify class 0 prototypes
                    class0_proto_mask = model_module.prototype_class_identity[:, 0].to(device)  # shape: [num_prototypes]
                    class0_proto_mask = class0_proto_mask.unsqueeze(0)  # shape: [1, num_prototypes]
                    class0_proto_mask = class0_proto_mask.expand(min_distances.shape[0], -1)  # shape: [batch_size, num_prototypes]

                    # --- Cluster Cost Calculation ---
                    # Encourages class 0 images to be close to class 0 prototypes.
                    if len(class0_indices) > 0:
                        min_distances_class0 = min_distances[class0_indices]  # [num_class0, num_prototypes]
                        class0_proto_mask_class0 = class0_proto_mask[class0_indices]

                        # Calculate inverted distances (similarity) for class 0
                        inverted_distances_class0, _ = torch.max((max_dist - min_distances_class0) * class0_proto_mask_class0, dim=1)
                        cluster_cost = torch.mean(max_dist - inverted_distances_class0)
                    else:
                        cluster_cost = torch.tensor(0.0, device=device)

                    # --- Separation Cost Calculation ---
                    # Encourages class 1 images to be far from class 0 prototypes.

                    # For training, detach features to prevent gradient updates to the CNN backbone
                    # based on separation cost (updates prototypes only).
                    if is_train:
                        features_detached = features.detach()

                        # Recalculate distances using detached features
                        distances_detached = model_module._l2_convolution(features_detached)

                        # Calculate min_distances from the detached distance map
                        min_distances_detached = -torch.nn.functional.max_pool2d(
                            -distances_detached,
                            kernel_size=(distances_detached.size(2), distances_detached.size(3))
                        )
                        min_distances_detached = min_distances_detached.view(distances_detached.size(0), -1)
                    else:
                        # During testing, we can use the standard min_distances
                        min_distances_detached = min_distances

                    # Identify indices for class 1 samples
                    class1_indices = (label == 1).nonzero(as_tuple=True)[0]
                    if len(class1_indices) > 0:
                        min_distances_class1 = min_distances_detached[class1_indices]
                        class0_proto_mask_class1 = class0_proto_mask[class1_indices]

                        # Calculate distance term relative to max_dist and min_dist
                        dist_term = (max_dist - min_distances_class1 - min_dist) * class0_proto_mask_class1
                        inverted_distances_class1, _ = torch.max(torch.nn.functional.relu(dist_term), dim=1)

                        separation_cost = torch.mean(inverted_distances_class1)
                    else:
                        separation_cost = torch.tensor(0.0, device=device)

                    # --- Average Separation Cost Calculation ---
                    if len(class1_indices) > 0:
                        min_distances_class1 = min_distances_detached[class1_indices]
                        class0_proto_mask_class1 = class0_proto_mask[class1_indices]
                        sum_dist = torch.sum(min_distances_class1 * class0_proto_mask_class1, dim=1)
                        count = torch.sum(class0_proto_mask_class1, dim=1)
                        avg_separation_cost = torch.mean(sum_dist / (count + 1e-8))
                    else:
                        avg_separation_cost = torch.tensor(0.0, device=device)

                    # L1 regularization (currently disabled/placeholder)
                    l1_mask = 1 - torch.t(model_module.prototype_class_identity).to(device)
                    l1 = torch.tensor(0.0, device=device)
                else:
                    # Generic cluster cost if not class specific
                    min_distance, _ = torch.min(min_distances, dim=1)
                    cluster_cost = torch.mean(min_distance)
                    model_module = model.module if hasattr(model, 'module') else model
                    l1 = torch.tensor(0.0, device=device)
                    separation_cost = torch.tensor(0.0).to(device)
                    avg_separation_cost = torch.tensor(0.0).to(device)

                # --- Statistics Update ---
                _, predicted = torch.max(output.data, 1)
                n_examples += target.size(0)
                n_correct += (predicted == target).sum().item()
                if len(class0_indices) > 0:
                    n_c0_examples += len(class0_indices)
                    n_c0_correct += (predicted[class0_indices] == target[class0_indices]).sum().item()
                n_batches += 1
                total_cross_entropy += cross_entropy.item()
                total_cluster_cost += cluster_cost.item()
                if class_specific:
                    total_separation_cost += separation_cost.item()
                    total_avg_separation_cost += avg_separation_cost.item()

            # --- Optimization Step ---
            if is_train:
                if class_specific:
                    if coefs is not None:
                        loss = (coefs['crs_ent'] * cross_entropy +
                            coefs['clst'] * cluster_cost +
                            coefs['sep'] * separation_cost )
                    else:
                        # Default weights: Cross Entropy + Cluster - Separation + L1
                        loss = cross_entropy + 0.8 * cluster_cost - 0.08 * separation_cost + 1e-4 * l1
                else:
                    if coefs is not None:
                        loss = (coefs['crs_ent'] * cross_entropy +
                            coefs['clst'] * cluster_cost )
                    else:
                        loss = cross_entropy + 0.8 * cluster_cost
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Clean up memory
            del input, target, output, predicted, min_distances
        end = time.time()

        # --- Logging ---
        log(f'\ttime: \t{end - start:.3f}')
        log(f'\tcross ent: \t{total_cross_entropy / n_batches:.4f}')
        log(f'\tcluster: \t{total_cluster_cost / n_batches:.4f}')
        if class_specific:
            log(f'\tseparation:\t{total_separation_cost / n_batches:.4f}')
            log(f'\tavg separation:\t{total_avg_separation_cost / n_batches:.4f}')
        log(f'\tc0 accu: \t\t{(n_c0_correct / n_c0_examples * 100) if n_c0_examples > 0 else 0.0:.2f}%')
        log(f'\taccu: \t\t{(n_correct / n_examples * 100) if n_examples > 0 else 0.0:.2f}%')

        model_module = model.module if hasattr(model, 'module') else model
        log(f'\tl1: \t\t{model_module.last_layer.weight.norm(p=1).item():.4f}')

        # Calculate average pair distance between prototypes
        p = model_module.prototype_vectors.view(model_module.num_prototypes, -1).cpu()
        with torch.no_grad():
            p_avg_pair_dist = torch.mean(list_of_distances(p, p))
        log(f'\tp dist pair: \t{p_avg_pair_dist.item():.4f}')

        # --- Plotting ---
        if stats_key is not None:
            self.stats[stats_key]['cross_entropy'].append(total_cross_entropy / n_batches)
            self.stats[stats_key]['cluster'].append(total_cluster_cost / n_batches)
            self.stats[stats_key]['separation'].append(total_separation_cost / n_batches if class_specific else 0)
            self.stats[stats_key]['c0_accu'].append(n_c0_correct / n_c0_examples * 100 if n_c0_examples > 0 else 0)
            self.stats[stats_key]['accu'].append(n_correct / n_examples * 100 if n_examples > 0 else 0)
            self.plotter.update_stats_plot(self.stats)

        return n_correct / n_examples

    def train(self, model, dataloader, optimizer, class_specific=False, coefs=None, log=ppnetLOGGER.info, device=None, epoch=None):
        """
        Wrapper to execute the training phase.
        Sets model to train mode and calls _train_or_test.
        """
        log('\ttrain')
        model.train()
        return self._train_or_test(model, dataloader, optimizer, class_specific, coefs, log, device, stats_key='train', epoch=epoch)

    def test(self, model, dataloader, class_specific=False, log=ppnetLOGGER.info, device=None, epoch=None):
        """
        Wrapper to execute the testing phase.
        Sets model to eval mode and calls _train_or_test.
        """
        log('\ttest')
        model.eval()
        return self._train_or_test(model, dataloader, None, class_specific, None, log, device, stats_key='test', epoch=epoch)

    def set_training_mode(self, model, mode, log=ppnetLOGGER.info):
        """
        Configures the trainable parameters of the model based on the training phase.

        Args:
            model: The ProtoPNet model.
            mode: The training phase ('warm', 'joint', 'stabilize', 'last').
            log: Logging function.
        """
        model_module = model.module if hasattr(model, 'module') else model

        if mode == 'joint':
            # Train everything except the last layer
            for p in model_module.features.parameters():
                p.requires_grad = True
            for p in model_module.add_on_layers.parameters():
                p.requires_grad = True
            model_module.prototype_vectors.requires_grad = True
            for p in model_module.last_layer.parameters():
                p.requires_grad = False
            log('\tjoint training mode')

        elif mode == 'stabilize':
            # Freeze everything except prototypes
            for p in model_module.features.parameters():
                p.requires_grad = False
            for p in model_module.add_on_layers.parameters():
                p.requires_grad = False
            model_module.prototype_vectors.requires_grad = True
            for p in model_module.last_layer.parameters():
                p.requires_grad = False
            log('\tstabilization training mode')

    # Fixed weights for the last fully connected layer so commenting this one out
        # elif mode == 'last':
        #     # Freeze everything (last layer training is usually handled separately)
        #     for p in model_module.features.parameters():
        #         p.requires_grad = False
        #     for p in model_module.add_on_layers.parameters():
        #         p.requires_grad = False
        #     model_module.prototype_vectors.requires_grad = False
        #     for p in model_module.last_layer.parameters():
        #         p.requires_grad = False
        #     log('\tlast layer only training mode')


# =========================
# DYNAMIC TRAIN/TEST PLOTTING
# =========================

class _TrainingPlotter:
    """
    Helper class to visualize training and testing statistics dynamically.
    Generates and saves plots for Cross Entropy, Cluster Cost, Separation Cost, and Accuracy.
    """
    def __init__(self, ppnet_config):
        self.config = ppnet_config
        # Set global plot style parameters
        plt.rcParams.update({
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
        })
        self.fig, self.axes = self.init_stats_plot()

    def init_stats_plot(self):
        """
        Initialize the subplot grid for statistics.
        Returns:
            fig: Matplotlib figure object.
            axes: Array of subplot axes.
        """
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        stat_names = ['Cross Entropy', 'Cluster', 'Separation', 'C0 Accuracy', 'Accuracy']
        for i in range(5):
            for j in range(2):
                axes[j, i].set_title(
                    f'{"Train" if j == 0 else "Test"} {stat_names[i]}',)
                axes[j, i].set_xlabel('Epoch')
        plt.tight_layout()
        return fig, axes

    def update_stats_plot(self, stats):
        """
        Update the plots with the latest statistics and save to disk.

        Args:
            stats: Dictionary containing lists of metric values for 'train' and 'test'.
        """
        start_epoch = 0
        stat_keys = ['cross_entropy', 'cluster', 'separation', 'c0_accu', 'accu']

        for i, key in enumerate(stat_keys):
            for j, split in enumerate(['train', 'test']):
                self.axes[j, i].cla()  # Clear previous plot

                if len(stats[split][key]) > start_epoch:
                    epochs_to_plot = list(range(start_epoch + 1, len(stats[split][key]) + 1))
                    values = stats[split][key][start_epoch:]
                    self.axes[j, i].plot(epochs_to_plot, values, label=split.capitalize())
                else:
                    self.axes[j, i].plot([], [], label=split.capitalize())

                self.axes[j, i].set_title(
                    f'{split.capitalize()} {key.replace("_", " ").title()}',)
                self.axes[j, i].set_xlabel('Epoch')
                self.axes[j, i].legend()

        plt.tight_layout()

        # Save figure to model directory
        self.fig.savefig(os.path.join(self.config.model_directory, 'training_stats.png'))
        ppnetLOGGER.info(
            f"Training statistics plot updated and saved to "
            f"{os.path.join(self.config.model_directory, 'training_stats.png')}"
        )
