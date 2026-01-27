# =============================================================================
# CONFIGURATION SETTINGS
# =============================================================================
import os
from types import SimpleNamespace
import configparser
import sys

 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

from .helper import Image_fraction_to_featuremap_patch_size

def load_ppnet_config(config: configparser.ConfigParser, analysis_directory: str, training_run:str, images_directory:str):
    """
    Initializes the configuration object for the ProtoPNet model.

    Parses parameters from the provided configuration object, sets up directory paths,
    defines model architecture, and establishes training hyperparameters.

    Args:
        config (configparser.ConfigParser): Parsed configuration file containing algorithm parameters.
        analysis_directory (str): Base directory for storing analysis results.
        training_run (str): Identifier for the specific training run, expected to contain dimension info.
        images_directory (str): Base directory containing input images.

    Returns:
        SimpleNamespace: An object containing all configuration attributes.
    """
    cfg = SimpleNamespace()

    # -------------------------------------------------------------------------
    # General Model Settings
    # -------------------------------------------------------------------------
    cfg.architecture = config.get('ProtopnetAlgorithmParameters', 'NumCNNLayers', fallback = '4')
    cfg.num_classes = 2
    cfg.img_size = 250
    primary_layer_emphasis = config.getboolean('ProtopnetAlgorithmParameters', 'PrimaryLayerEmphasis', fallback = False)
    cfg.input_channels = 3 if not primary_layer_emphasis else 4
    cfg.prototype_activation_function = 'log'
    cfg.add_on_layers_type = 'regular'

    # -------------------------------------------------------------------------
    # CNN Architecture Configuration
    # -------------------------------------------------------------------------
    # Define CNN layer structure based on the chosen architecture depth
    if cfg.architecture == '3':
        cfg.cnn_layers = [
            {'out_channels': 8, 'kernel_size': 3, 'stride': 1, 'padding': 1},
            {'out_channels': 8, 'kernel_size': 3, 'stride': 1, 'padding': 1},
            {'out_channels': 8, 'kernel_size': 5, 'stride': 1, 'padding': 1},
        ]
    elif cfg.architecture == '4':
        cfg.cnn_layers = [
            {'out_channels': 8, 'kernel_size': 3, 'stride': 1, 'padding': 1},
            {'out_channels': 8, 'kernel_size': 3, 'stride': 1, 'padding': 1},
            {'out_channels': 8, 'kernel_size': 5, 'stride': 1, 'padding': 1},
            {'out_channels': 8, 'kernel_size': 5, 'stride': 1, 'padding': 1},
        ]
    elif cfg.architecture == '5':
        cfg.cnn_layers = [
            {'out_channels': 8, 'kernel_size': 3, 'stride': 1, 'padding': 1},
            {'out_channels': 8, 'kernel_size': 3, 'stride': 1, 'padding': 1},
            {'out_channels': 8, 'kernel_size': 5, 'stride': 1, 'padding': 1},
            {'out_channels': 8, 'kernel_size': 5, 'stride': 1, 'padding': 1},
            {'out_channels': 8, 'kernel_size': 3, 'stride': 1, 'padding': 1},
        ]
    else:
        raise ValueError(f"Unsupported base architecture: {cfg.architecture}. Please select either '3', '4' or '5'.")

    # -------------------------------------------------------------------------
    # Prototype Layer Configuration
    # -------------------------------------------------------------------------
    cfg.layer_to_featuremap = {'0':int(cfg.img_size), '1':125, '2':62, '3':30, '4':14, '5':7} # Maps CNN layer index to corresponding feature map size

    cfg.prototype_fraction_height = config.getfloat('ProtopnetAlgorithmParameters','PrototypeFractionHeight', fallback = 0.1)
    cfg.prototype_fraction_width = config.getfloat('ProtopnetAlgorithmParameters','PrototypeFractionWidth', fallback = 0.1)

    cfg.num_prototypes = config.getint('ProtopnetAlgorithmParameters', 'NumPrototypes', fallback = 3)
    cfg.prototype_height, cfg.prototype_width = Image_fraction_to_featuremap_patch_size(patch_fraction_height = cfg.prototype_fraction_height,
                                                               patch_fraction_width = cfg.prototype_fraction_width,
                                                               layer= cfg.architecture,
                                                               layer_to_featuremap=cfg.layer_to_featuremap)

    ppnetLOGGER.info(f"Prototype shape set to: {cfg.prototype_height} x {cfg.prototype_width}")

    # Define the shape of the prototype tensor: (num_prototypes, channels, height, width)
    cfg.prototype_shape = (cfg.num_prototypes, cfg.cnn_layers[-1]['out_channels'],cfg.prototype_height, cfg.prototype_width)

    # -------------------------------------------------------------------------
    # Experiment Paths and Directories
    # -------------------------------------------------------------------------
    cfg.training_run = training_run

    # Extract image domain dimensions from the training run identifier string
    # Assumes format: 'Name_HeightXWidth_...'
    cfg.imagedomain_height = cfg.training_run.split('_')[1].split('X')[0]
    cfg.imagedomain_width = cfg.training_run.split('_')[1].split('X')[1]

    cfg.model_directory = os.path.join(analysis_directory, training_run, f'{cfg.prototype_height}X{cfg.prototype_width}_prototypes')

    # Set up input and output paths
    cfg.raw_images_path = os.path.join(images_directory, 'images')
    cfg.data_path = os.path.join(cfg.model_directory, 'Images')
    cfg.train_dir = os.path.join(cfg.data_path, 'train/')
    cfg.test_dir = os.path.join(cfg.data_path, 'test/')
    cfg.postp_dir = os.path.join(cfg.data_path, 'postp')
    cfg.train_push_dir = os.path.join(cfg.data_path, 'train/')

    # -------------------------------------------------------------------------
    # Data Processing & Normalization
    # -------------------------------------------------------------------------
    cfg.split_ratio_defect = config.getfloat('ProtopnetAlgorithmParameters', 'DefectTrain-TestSplit', fallback = 0.8)
    cfg.split_ratio_nondefect = config.getfloat('ProtopnetAlgorithmParameters', 'NonDefectTrain-TestSplit', fallback = cfg.split_ratio_defect)

    cfg.class_mapping = {
        'class_1': 'defect',
        'class_2': 'nondefect'
    }

    # Normalization statistics (RGB order)
    cfg.mean = (0.485, 0.456, 0.406)
    cfg.std = (0.229, 0.224, 0.225)

    # -------------------------------------------------------------------------
    # Training Hyperparameters
    # -------------------------------------------------------------------------
    # Batch sizes
    cfg.train_batch_size = 256
    cfg.test_batch_size = 256
    cfg.train_push_batch_size = 256

    # Learning rates
    cfg.joint_optimizer_lrs = {
        'features': 1e-3,
        'add_on_layers': 1e-3,
        'prototype_vectors': 1e-2
    }
    cfg.joint_lr_step_size = 20
    cfg.joint_lr_gamma = 1

    cfg.warm_optimizer_lrs = {
        'add_on_layers': 3e-3,
        'prototype_vectors': 3e-3
    }
    cfg.last_layer_optimizer_lr = 1e-3

    # Loss function coefficients
    cfg.coefs = {
        'crs_ent': 1,    # Cross-entropy
        'clst': 0.4,     # Cluster cost
        'sep': 0.4,      # Separation cost
        'l1': 1e-4,      # L1 regularization
    }

    # Distance constraints
    cfg.max_dist = 8
    cfg.min_dist = 0

    # Other training flags
    cfg.incorrect_strength = 0
    cfg.last_layer_tuning = False

    # -------------------------------------------------------------------------
    # Training Schedule
    # -------------------------------------------------------------------------
    cfg.num_train_epochs = 51
    cfg.num_warm_epochs = 0
    cfg.push_start = 20
    cfg.push_frequency = 20

    # Calculate epochs where prototype projection (push) occurs
    cfg.push_epochs = [i for i in range(cfg.num_train_epochs) if i % cfg.push_frequency == 0]

    cfg.save_model_interval = cfg.push_frequency
    cfg.post_push_stabilization_epochs = 10
    cfg.last_layer_training_epochs = 0

    # -------------------------------------------------------------------------
    # Visualization & Post-processing
    # -------------------------------------------------------------------------
    cfg.k_nearest = config.getint('ProtopnetAlgorithmParameters', 'Knearest', fallback = 10)
    cfg.target_accuracy = 0.95
    cfg.postp_l2_margin = 1

    return cfg
