import os
import sys
import random
import shutil
import requests
from tqdm import tqdm
 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

from .helper import natural_key

class DatasetManager:
    """
    Manages dataset operations including preparation, splitting into train/test/post-processing sets,
    and verification of the directory structure for the ProtoPNet model.
    """
    def __init__(self, ppnet_config):
        self.config = ppnet_config

    def setup_custom_binary_dataset(self):
        """
        Organizes the raw image data into structured directories for training, testing, and post-processing analysis.

        It splits the 'targets' and 'nontargets' classes based on indices provided in the configuration.
        - Creates 'train', 'test', and 'postp' subdirectories.
        - 'targets' are sorted naturally before splitting.
        - 'nontargets' are shuffled randomly before splitting.
        - Filtering logic is applied for 'postp' images in the 'targets' class to only select the original images (exclusing the augmented images).
        """
        data_path = self.config.data_path
        class_names = ['targets', 'nontargets']
        split_ratio_d = self.config.split_ratio_defect
        split_ratio_nd = self.config.split_ratio_nondefect

        ppnetLOGGER.info(f"Setting up custom binary dataset in {data_path} with Defect train-test split ratio: {split_ratio_d}, Non-Defect train-test split ratio: {split_ratio_nd}")

        # Initialize directory structure for train, test, and post-processing sets
        for split in ['train', 'test', 'postp']:
            for class_name in class_names:
                split_dir = os.path.join(data_path, split, class_name)
                os.makedirs(split_dir, exist_ok=True)

        for class_name in class_names:
            src_dir = os.path.join(data_path, class_name)
            if not os.path.exists(src_dir):
                ppnetLOGGER.info(f"Source folder missing: {src_dir}")
                continue

            # Logic for handling defect images: sorted order and add images to train and test, apply post-processing filter to select the original images and exclude the augmented images
            if class_name == 'targets':
                images = sorted([f for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))], key=natural_key)
                train_imgs_index_d = int(len(images) * split_ratio_d)
                train_imgs = images[:train_imgs_index_d]
                test_imgs = images[train_imgs_index_d:]
                # Filter to select original images and omit augmentation/rotation images into post-processing dataset
                postp_imgs = [img for img in images
                            if ('rot180' not in img) and
                                ('aug0' in img) and
                                img.endswith('.png')
                            ]

            # Logic for handling non-target images: random shuffle and select images till the split_idx_nd from config for Train dataset
            # and next 1000 images for the test dataset, all images used for post-processing
            else:
                images = [f for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                random.shuffle(images)
                train_imgs_index_nd = int(len(images) * split_ratio_nd)
                train_imgs = images[:train_imgs_index_nd]
                test_imgs = images[train_imgs_index_nd:]
                postp_imgs = images

            # Copy images to the training directory
            for img in train_imgs:
                src = os.path.join(src_dir, img)
                dst = os.path.join(data_path, 'train', class_name, img)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)

            # Copy images to the testing directory
            for img in test_imgs:
                src = os.path.join(src_dir, img)
                dst = os.path.join(data_path, 'test', class_name, img)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)

            # Copy images to the post-processing directory
            for img in postp_imgs:
                src = os.path.join(src_dir, img)
                dst = os.path.join(data_path, 'postp', class_name, img)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)

        ppnetLOGGER.info("Custom dataset split complete.")

    def verify_dataset(self):
        """
        Validates that the necessary dataset directories exist and contain images.
        Returns True if the structure is valid, False otherwise.
        """
        required_dirs = [
            os.path.join(self.config.train_dir, 'targets'),
            os.path.join(self.config.train_dir, 'nontargets'),
            os.path.join(self.config.test_dir, 'targets'),
            os.path.join(self.config.test_dir, 'nontargets')
        ]
        all_good = True
        for dir_path in required_dirs:
            if not os.path.exists(dir_path):
                ppnetLOGGER.info(f"Missing directory: {dir_path}")
                all_good = False
            else:
                count = len([f for f in os.listdir(dir_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                ppnetLOGGER.info(f"{dir_path}: {count} images")
        return all_good


def download_file(url, destination):
    """
    Downloads a file from a specified URL to a local destination path, displaying a progress bar.
    """
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))

    with open(destination, 'wb') as file, tqdm(
        desc=os.path.basename(destination),
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            size = file.write(chunk)
            bar.update(size)
