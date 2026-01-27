import os
import torch
from torchvision import datasets, transforms
import sys

from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

from . import model
from .image_preprocessing import FourChannelImageFolder, RGBTransform, PreprocessInput
from .helper import save_model_w_condition, create_logger, makedir
from .train_and_test import TrainAndTest
from . import push
from .training_analysis import analyze_model
from .postprocessing import complete_postprocessing

def _setup_dataloaders(PPNetConfig):
    """
    Configures and returns data loaders for the training set, the push set (for prototype projection),
    and the test set. Handles both standard RGB (3-channel) and custom 4-channel inputs.
    """
    if PPNetConfig.input_channels < 4:
        # Standard RGB or Grayscale processing
        normalize = transforms.Normalize(mean=PPNetConfig.mean, std=PPNetConfig.std)

        # Training dataset with normalization
        train_dataset = datasets.ImageFolder(
            PPNetConfig.train_dir,
            transforms.Compose([
                transforms.Resize(size=(PPNetConfig.img_size, PPNetConfig.img_size)),
                transforms.ToTensor(),
                normalize,
            ]))
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=PPNetConfig.train_batch_size, shuffle=True,
            num_workers=4, pin_memory=False)

        # Push dataset without normalization (raw images needed for visualization/projection)
        train_push_dataset = datasets.ImageFolder(
            PPNetConfig.train_push_dir,
            transforms.Compose([
                transforms.Resize(size=(PPNetConfig.img_size, PPNetConfig.img_size)),
                transforms.ToTensor(),
            ]))
        train_push_loader = torch.utils.data.DataLoader(
            train_push_dataset, batch_size=PPNetConfig.train_push_batch_size, shuffle=False,
            num_workers=4, pin_memory=False)

        # Test dataset with normalization
        test_dataset = datasets.ImageFolder(
            PPNetConfig.test_dir,
            transforms.Compose([
                transforms.Resize(size=(PPNetConfig.img_size, PPNetConfig.img_size)),
                transforms.ToTensor(),
                normalize,
            ]))
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=PPNetConfig.test_batch_size, shuffle=False,
            num_workers=4, pin_memory=False)

        # Push dataset without normalization (raw images needed for visualization/projection)
        postp_dataset = datasets.ImageFolder(
            PPNetConfig.postp_dir,
            transforms.Compose([
                transforms.Resize(size=(PPNetConfig.img_size, PPNetConfig.img_size)),
                transforms.ToTensor(),
            ]))
        postp_loader = torch.utils.data.DataLoader(
            postp_dataset, batch_size=PPNetConfig.test_batch_size, shuffle=False,
            num_workers=4, pin_memory=False)

    else:
        # Custom 4-channel processing
        transform = RGBTransform(PPNetConfig)
        train_dataset = FourChannelImageFolder(
            PPNetConfig.train_dir, ppnet_config=PPNetConfig, transform=transform
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=PPNetConfig.train_batch_size, shuffle=True,
            num_workers=4, pin_memory=False)

        train_push_dataset = FourChannelImageFolder(
            PPNetConfig.train_push_dir, ppnet_config=PPNetConfig, transform=None
        )
        train_push_loader = torch.utils.data.DataLoader(
            train_push_dataset, batch_size=PPNetConfig.train_push_batch_size, shuffle=False,
            num_workers=4, pin_memory=False)

        test_dataset = FourChannelImageFolder(
            PPNetConfig.test_dir, ppnet_config=PPNetConfig, transform=transform
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=PPNetConfig.test_batch_size, shuffle=False,
            num_workers=4, pin_memory=False)
        postp_dataset = FourChannelImageFolder(
            PPNetConfig.postp_dir, ppnet_config=PPNetConfig, transform=None
        )
        postp_loader = torch.utils.data.DataLoader(
            postp_dataset, batch_size=PPNetConfig.test_batch_size, shuffle=False,
            num_workers=4, pin_memory=False)

    return train_loader, train_push_loader, test_loader, postp_loader


def _setup_optimizers(ppnet, PPNetConfig):
    """
    Initializes and returns optimizers for different training phases:
    1. Joint optimizer: Trains features, add-on layers, and prototypes.
    2. Warm optimizer: Trains add-on layers and prototypes (features frozen).
    3. Stabilize optimizer: Trains only prototypes.
    4. Last layer optimizer: Trains the final classification layer.
    """
    # Optimizer for joint training of all layers
    joint_optimizer_specs = [
        {'params': ppnet.features.parameters(), 'lr': PPNetConfig.joint_optimizer_lrs['features'], 'weight_decay': 1e-3},
        {'params': ppnet.add_on_layers.parameters(), 'lr': PPNetConfig.joint_optimizer_lrs['add_on_layers'], 'weight_decay': 1e-3},
        {'params': ppnet.prototype_vectors, 'lr': PPNetConfig.joint_optimizer_lrs['prototype_vectors']},
    ]
    joint_optimizer = torch.optim.Adam(joint_optimizer_specs)
    joint_lr_scheduler = torch.optim.lr_scheduler.StepLR(joint_optimizer, step_size=PPNetConfig.joint_lr_step_size, gamma=PPNetConfig.joint_lr_gamma)

    # Optimizer for warm-up phase (feature extractor frozen)
    warm_optimizer_specs = [
        {'params': ppnet.add_on_layers.parameters(), 'lr': PPNetConfig.warm_optimizer_lrs['add_on_layers'], 'weight_decay': 1e-3},
        {'params': ppnet.prototype_vectors, 'lr': PPNetConfig.warm_optimizer_lrs['prototype_vectors']},
    ]
    warm_optimizer = torch.optim.Adam(warm_optimizer_specs)

    # Optimizer for prototype stabilization
    stabilize_optimizer_specs = [
        {'params': ppnet.prototype_vectors, 'lr': PPNetConfig.joint_optimizer_lrs['prototype_vectors']}
    ]
    stabilize_optimizer = torch.optim.Adam(stabilize_optimizer_specs)

    # Optimizer for the last fully connected layer
    last_layer_optimizer_specs = [{'params': ppnet.last_layer.parameters(), 'lr': PPNetConfig.last_layer_optimizer_lr}]
    last_layer_optimizer = torch.optim.Adam(last_layer_optimizer_specs)

    return joint_optimizer, joint_lr_scheduler, warm_optimizer, stabilize_optimizer, last_layer_optimizer


def _run_last_layer_tuning(trainer, ppnet_multi, train_loader, test_loader, last_layer_optimizer, PPNetConfig, log, device, epoch, model_dir):
    """
    Executes the fine-tuning loop for the last classification layer.
    This optimizes the weights connecting prototype similarity scores to classes.
    """
    log('Fine-tuning last layer...')
    trainer.set_training_mode(ppnet_multi, 'last', log)
    for i in range(PPNetConfig.last_layer_training_epochs):
        log(f'\tLast layer iteration: {i}')
        _ = trainer.train(ppnet_multi, train_loader, last_layer_optimizer, class_specific=True, coefs=PPNetConfig.coefs, log=log, device=device)
        accu = trainer.test(ppnet_multi, test_loader, class_specific=True, log=log, device=device)

        # Save model state on the final iteration
        if i == PPNetConfig.last_layer_training_epochs - 1:
            save_model_w_condition(ppnet_multi.module, model_dir, f'{epoch}_{i}push', accu, PPNetConfig.target_accuracy, log)

def _run_postpush_stabilization(trainer, ppnet_multi, train_loader, test_loader, stabilize_optimizer, PPNetConfig, log, device, epoch, model_dir):
    """
    Executes the stabilization loop after prototype projection (push).
    This fine-tunes prototype vectors to ensure they remain representative after being projected onto training patches.
    """
    log('Stabilizing prototypes after push...')
    trainer.set_training_mode(ppnet_multi, 'stabilize', log)
    for i in range(PPNetConfig.post_push_stabilization_epochs):
        log(f'\tStabilization iteration: {i}')
        _ = trainer.train(ppnet_multi, train_loader, stabilize_optimizer, class_specific=True, coefs=PPNetConfig.coefs, log=log, device=device)
        accu = trainer.test(ppnet_multi, test_loader, class_specific=True, log=log, device=device)

        # Save model state on the final iteration
        if i == PPNetConfig.post_push_stabilization_epochs - 1:
            save_model_w_condition(ppnet_multi, model_dir, f'{epoch}_push_stabilize', accu, PPNetConfig.target_accuracy, log)

def training(model_dir, device, PPNetConfig):
    """
    Main training pipeline for ProtoPNet.

    Orchestrates the entire training process including:
    1. Data loading and logging setup.
    2. Model construction and optimizer initialization.
    3. Warm-up training phase.
    4. Joint training phase.
    5. Periodic prototype projection (pushing prototypes to nearest training patches).
    6. Post-push stabilization and last-layer fine-tuning.
    7. Model evaluation and checkpointing.
    """

    # Initialize logging
    log, logclose = create_logger(os.path.join(model_dir, 'train.log'))

    # Create directory for saving result images
    results_dir = os.path.join(model_dir, 'Results')
    makedir(results_dir)

    # Prepare data loaders
    train_loader, train_push_loader, test_loader, postp_loader = _setup_dataloaders(PPNetConfig)

    log(f'Training set size: {len(train_loader.dataset)}')
    log(f'Push set size: {len(train_push_loader.dataset)}')
    log(f'Test set size: {len(test_loader.dataset)}')
    log(f'Class names: {train_loader.dataset.classes}')

    # Build the ProtoPNet model
    ppnet = model.construct_PPNet(PPNetConfig)
    ppnet = ppnet.to(device)
    ppnet_multi = torch.nn.DataParallel(ppnet) if device.type == 'cuda' else ppnet

    # Initialize optimizers and schedulers
    joint_optimizer, joint_lr_scheduler, warm_optimizer, stabilize_optimizer, last_layer_optimizer = _setup_optimizers(ppnet, PPNetConfig)

    # Initialize training helper
    trainer = TrainAndTest(PPNetConfig)

    # Main training loop
    log('Starting training...')
    for epoch in range(PPNetConfig.num_train_epochs):
        log(f'Epoch: {epoch}')

        # Determine training phase: Warm-up or Joint
        if epoch < PPNetConfig.num_warm_epochs:
            trainer.set_training_mode(ppnet_multi, 'warm', log)
            _ = trainer.train(ppnet_multi, train_loader, warm_optimizer, class_specific=True, coefs=PPNetConfig.coefs, log=log, device=device, epoch=epoch)
        else:
            trainer.set_training_mode(ppnet_multi, 'joint', log)
            _ = trainer.train(ppnet_multi, train_loader, joint_optimizer, class_specific=True, coefs=PPNetConfig.coefs, log=log, device=device, epoch=epoch)
            joint_lr_scheduler.step()

        # Evaluate model accuracy
        accu = trainer.test(ppnet_multi, test_loader, class_specific=True, log=log, device=device, epoch=epoch)

        # Save periodic checkpoints
        if epoch > 0 and epoch % PPNetConfig.save_model_interval == 0:
            save_model_w_condition(ppnet, model_dir, f'{epoch}nopush', accu, PPNetConfig.target_accuracy, log)

        # Handle Prototype Projection (Push)
        if epoch >= PPNetConfig.push_start and epoch in PPNetConfig.push_epochs:
            log('Executing prototype push...')
            push.push_prototypes(
                train_push_loader, ppnet_multi, ppnet_config = PPNetConfig  , class_specific=True,
                preprocess_input_function=PreprocessInput(PPNetConfig),
                prototype_layer_stride=1, root_dir_for_saving_prototypes=results_dir,
                epoch_number=epoch, prototype_img_filename_prefix='prototype-img',
                prototype_self_act_filename_prefix='prototype-self-act',
                proto_bound_boxes_filename_prefix='bb',
                save_prototype_class_identity=True, log=log, device=device
            )

            # Optional: Stabilize prototypes after pushing
            if PPNetConfig.post_push_stabilization_epochs > 0:
                _run_postpush_stabilization(trainer, ppnet_multi, train_loader, test_loader, stabilize_optimizer, PPNetConfig, log, device, epoch, model_dir)

            # Optional: Fine-tune last layer after pushing
            if PPNetConfig.prototype_activation_function != 'linear' and PPNetConfig.last_layer_tuning:
                _run_last_layer_tuning(trainer, ppnet_multi, train_loader, test_loader, last_layer_optimizer, PPNetConfig, log, device, epoch, model_dir)

            # Evaluate and save model after push operations
            accu = trainer.test(ppnet_multi, test_loader, class_specific=True, log=log, device=device)
            save_model_w_condition(ppnet, model_dir, f'{epoch}push', accu, PPNetConfig.target_accuracy, log)

            # Perform analysis and post-processing
            analyze_model(ppnet_multi, results_dir, postp_loader, PPNetConfig, epoch, device)
            complete_postprocessing(ppnet_multi, results_dir, postp_loader, PPNetConfig, epoch, device)


            #
    log('Training completed!')
    logclose()
    return ppnet_multi
