## Code Workflow

The primary entry point for training the model is `training.py`. Below is the execution pipeline:

1.  **Initialization (`training.py`)**
    *   The `training()` function is called with model directory, device, and configuration.
    *   It initializes the `TrainAndTest` object from `train_and_test.py`.

2.  **Training Loop**
    *   Iterates through epochs defined in `PPNetConfig`.
    *   **Training Phase**: Calls `trainer.train()` (`train_and_test.py`), which performs forward/backward passes using `PPNet` (`model.py`).
    *   **Evaluation Phase**: Calls `trainer.test()` (`train_and_test.py`) to calculate accuracy on the test set.
    *   **Checkpointing**: Calls `save_model_w_condition()` (`helper.py`) to save the model if accuracy improves.

3.  **Prototype Projection (Push Phase)**
    *   Occurs at specific epochs defined by `push_epochs`.
    *   Calls `push.push_prototypes()` (`push.py`):
        *   Iterates through the training set to find nearest patches to prototypes.
        *   Updates prototype vectors in the model.
        *   Saves visualization artifacts (original images with bounding boxes, heatmaps) using `helper.py` functions.

4.  **Post-Push Operations**
    *   **Stabilization**: Optionally runs `_run_postpush_stabilization` to retrain prototype tensors.
    *   **Re-evaluation**: Calls `trainer.test()` again to measure performance after the push.

5.  **Analysis and Post-processing**
    *   **Nearest Patch Analysis**: Calls `analyze_model()` (`training_analysis.py`):
        *   Uses `find_k_nearest_patches_to_prototypes()` to identify and save the top-k patches for each prototype across Train, Test, and Post-processing datasets.
    *   **Comprehensive Post-processing**: Calls `complete_postprocessing()` (`postprocessing.py`):
        *   Initializes `Postprocessor`.
        *   `plot_l2_min_distribution()`: Visualizes distance distributions.
        *   `analyse_prototype_coverage()`: Calculates how well prototypes cover classes.
        *   `compute_prototype_pairwise_distances()`: Checks diversity of prototypes.
        *   `prototype_nearest_images()`: Generates a grid of prototypes and their nearest matches.
