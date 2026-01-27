import os
import cv2
import numpy as np
import sys
 
from flow.SetupLogging import SetupLogging
ppnetLOGGER = SetupLogging('DEBUG', file_name = 'ppnet_analysis.log').Get()

class ImageAugmentor:
    """
    A class to handle image augmentation, cropping, and preprocessing for a dataset.
    It supports generating random crops, resizing, channel manipulation based on color masks,
    and calculating dataset statistics.
    """
    def __init__(self, source_dir, destination_dir, image_h, image_w, channels ):
        self.source_dir = source_dir
        self.destination_dir = destination_dir
        self.image_h = image_h
        self.image_w = image_w
        self.channels = channels
        os.makedirs(self.destination_dir, exist_ok=True)

    def generate_offsets(self,num_images):
        """
        Generates a list of crop offsets for data augmentation.
        For each image, it creates a list containing the center offset (0,0)
        and 4 additional random offsets within a calculated range (+/- image height/16).
        """
        offsets = []
        # Calculate the range for random offsets based on image height
        offset_range = int(self.image_h/2*0.125)
        for _ in range(num_images):
            # Start with the center crop (0, 0)
            pairs = [(0, 0)]
            # Generate 4 random (x, y) pairs within the offset range
            pairs += [tuple(np.random.randint(-1*offset_range, offset_range, size=2)) for _ in range(4)]
            offsets.append(pairs)
        return offsets

    def image_augmentation(self):
        """
        Performs image augmentation and preprocessing.

        For 'targets':
            - Applies random cropping using generated offsets.
            - Resizes images to 250x250.
            - Generates a mask based on primary layer colors.
            - Optionally adds the mask as a 4th channel if input channels == 4.
            - Blacks out pixels where first 3 layers overlap.
            - Calculates mean and standard deviation of the processed images.

        For 'nontargets':
            - Applies center cropping (no random offsets).
            - Performs the same resizing and color processing as 'targets'.

        Returns:
            tuple: (mean, std) of the 'targets' class images (BGR channels).
        """
        os.makedirs(self.destination_dir, exist_ok=True)
        primary_layer_colors = [[180, 119, 31],
                                [97, 123, 143],
                                [79, 135, 110],
                                [112, 139, 37]]

        # Initialize accumulators for calculating mean and std deviation for targets
        sum_def = np.zeros(3, dtype=np.float64)
        sq_sum_def = np.zeros(3, dtype=np.float64)
        count_def = 0

        for image_class in os.listdir(self.source_dir):
            ppnetLOGGER.info("Processing class_directory: %s in %s", image_class, self.source_dir)
            class_source_directory = os.path.join(self.source_dir, image_class)
            images = [f for f in os.listdir(class_source_directory) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            ppnetLOGGER.info("Found %d images in class_directory: %s", len(images), image_class)
            if image_class == 'targets':
                class_destination_directory = os.path.join(self.destination_dir, image_class)
                os.makedirs(class_destination_directory, exist_ok=True)
                # Generate crop offsets for augmentation
                offsets = self.generate_offsets(len(images))

                for idx, image_name in enumerate(images):
                    img_path = os.path.join(class_source_directory, image_name)
                    image = cv2.imread(img_path, cv2.IMREAD_COLOR)
                    size = image.shape[0]
                    # Apply each offset to generate multiple augmented versions of the image
                    for aug_idx, (dx, dy) in enumerate(offsets[idx]):
                        center_x, center_y = size//2 + dx, size//2 + dy
                        half_h, half_w = self.image_h // 2, self.image_w // 2
                        # Calculate crop coordinates ensuring they are within image bounds
                        start_y = max(center_y - half_h, 0)
                        end_y = min(center_y + half_h, image.shape[0])
                        start_x = max(center_x - half_w, 0)
                        end_x = min(center_x + half_w, image.shape[1])

                        cropped_image = image[start_y:end_y, start_x:end_x, :]

                        # Resize the cropped image to a fixed size of 250x250
                        resized_image = cv2.resize(cropped_image, (250, 250), interpolation=cv2.INTER_NEAREST)

                        # Create a boolean mask where pixels match any of the primary layer colors
                        mask_primarylayer = np.zeros(resized_image.shape[:2], dtype=bool)
                        for color in primary_layer_colors:
                            current = (resized_image[:, :, :3] == color).all(axis=2)
                            mask_primarylayer |= current

                        if self.channels == 4:
                            # Append the mask as the 4th channel (Alpha)
                            mask = np.zeros_like(mask_primarylayer, dtype=np.uint8)
                            mask[mask_primarylayer] = 255
                            resized_image = np.concatenate([resized_image, mask[..., np.newaxis]], axis=2)

                        # Save the processed augmented image
                        aug_image_name = f"{os.path.splitext(image_name)[0]}_aug{aug_idx}.png"
                        aug_image_path = os.path.join(class_destination_directory, aug_image_name)
                        cv2.imwrite(aug_image_path, resized_image)

                        # Update statistics accumulators using the BGR values normalized to [0, 1]
                        bgr = resized_image[:, :, :3].astype(np.float32) / 255.0
                        h, w, _ = bgr.shape
                        n_pix = h * w
                        flat = bgr.reshape(-1, 3)
                        sum_def += flat.sum(axis=0)
                        sq_sum_def += (flat ** 2).sum(axis=0)
                        count_def += n_pix

                        # rotated version
                        rotated_img = cv2.rotate(resized_image, cv2.ROTATE_180)
                        rotated_image_path = aug_image_path.replace('.png', '_rot180.png')
                        cv2.imwrite(rotated_image_path, rotated_img)

                        # update stats for rotated image as well
                        bgr_rot = rotated_img[:, :, :3].astype(np.float32) / 255.0
                        flat_rot = bgr_rot.reshape(-1, 3)
                        sum_def += flat_rot.sum(axis=0)
                        sq_sum_def += (flat_rot ** 2).sum(axis=0)
                        count_def += n_pix

            elif image_class == 'nontargets':
                class_destination_directory = os.path.join(self.destination_dir, image_class)
                os.makedirs(class_destination_directory, exist_ok=True)
                for idx, image_name in enumerate(images):
                    img_path = os.path.join(class_source_directory, image_name)
                    image = cv2.imread(img_path, cv2.IMREAD_COLOR)
                    size = image.shape[0]
                    # Use center crop without offsets
                    center_x, center_y = size//2 , size//2
                    half_h, half_w = self.image_h // 2, self.image_w // 2
                    # Calculate crop coordinates
                    start_y = max(center_y - half_h, 0)
                    end_y = min(center_y + half_h, image.shape[0])
                    start_x = max(center_x - half_w, 0)
                    end_x = min(center_x + half_w, image.shape[1])

                    cropped_image = image[start_y:end_y, start_x:end_x, :]

                    # Resize to fixed size 250x250
                    resized_image = cv2.resize(cropped_image, (250, 250), interpolation=cv2.INTER_NEAREST)

                    # Create mask for primary layer colors
                    mask_primarylayer = np.zeros(resized_image.shape[:2], dtype=bool)
                    for color in primary_layer_colors:
                        current = (resized_image[:, :, :3] == color).all(axis=2)
                        mask_primarylayer |= current

                    if self.channels == 4:
                        # Append mask as 4th channel
                        mask = np.zeros_like(mask_primarylayer, dtype=np.uint8)
                        mask[mask_primarylayer] = 255
                        resized_image = np.concatenate([resized_image, mask[..., np.newaxis]], axis=2)

                    # Save the processed image
                    aug_image_path = os.path.join(class_destination_directory, image_name)
                    cv2.imwrite(aug_image_path, resized_image)

        # Calculate final mean and standard deviation for the 'targets' class in BGR channels
        if count_def > 0:
            mean_def = sum_def / count_def
            var_def = (sq_sum_def / count_def) - (mean_def ** 2)
            std_def = np.sqrt(np.clip(var_def, 1e-8, None))
        else:
            mean_def = np.zeros(3, dtype=np.float64)
            std_def = np.ones(3, dtype=np.float64)

        return mean_def[::-1], std_def[::-1]  # Return in RGB order

    def image_crop(self):
        """
        Crops images from the source directory around the center and saves them to a new directory.

        This method processes all classes found in the source directory. It creates a new
        destination folder with the suffix '_original' for each class.
        The images are cropped to the configured height and width around the center
        and then resized to match the configured dimensions (self.image_w, self.image_h).
        No data augmentation or channel modification is performed here.
        """
        os.makedirs(self.destination_dir, exist_ok=True)

        for image_class in os.listdir(self.source_dir):
            class_source_directory = os.path.join(self.source_dir, image_class)
            if not os.path.isdir(class_source_directory):
                continue

            images = [
                f for f in os.listdir(class_source_directory)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            if not images:
                continue

            ppnetLOGGER.info("[image_crop] Processing class_directory: %s in %s", image_class, self.source_dir)
            # Create destination directory with '_original' suffix
            class_destination_directory = os.path.join(
                self.destination_dir,
                image_class + "_original"
            )
            os.makedirs(class_destination_directory, exist_ok=True)

            for image_name in images:
                img_path = os.path.join(class_source_directory, image_name)
                image = cv2.imread(img_path, cv2.IMREAD_COLOR)
                if image is None:
                    ppnetLOGGER.warning("[image_crop] Warning: failed to read %s, skipping.", img_path)
                    continue

                size = image.shape[0]
                if image_class == 'targets':
                    # Center crop coordinates
                    center_x, center_y = size // 2, size // 2
                elif image_class == 'nontargets':
                    center_x, center_y = size // 2, size // 2
                else:
                    # Skip directories that are not 'targets' or 'nontargets'
                    continue

                half_h, half_w = self.image_h // 2, self.image_w // 2
                start_y = max(center_y - half_h, 0)
                end_y = min(center_y + half_h, image.shape[0])
                start_x = max(center_x - half_w, 0)
                end_x = min(center_x + half_w, image.shape[1])

                cropped_image = image[start_y:end_y, start_x:end_x, :]

                # Resize to the configured dimensions
                resized_image = cv2.resize(
                    cropped_image,
                    (self.image_w, self.image_h),
                    interpolation=cv2.INTER_NEAREST,
                )

                out_path = os.path.join(class_destination_directory, image_name)
                cv2.imwrite(out_path, resized_image)


    def run(self):
        """
        Executes the image processing pipeline.

        First, it runs `image_crop` to save center-cropped original versions of the images.
        Then, it runs `image_augmentation` to generate augmented datasets and calculate statistics.

        Returns:
            tuple: (mean, std) of the 'targets' class from the augmentation step.
        """
        if self.channels == 4:
            ppnetLOGGER.info("Saving the original images with 3 channels for Primary Layer emphasis == True...")
            self.image_crop()
        return self.image_augmentation()
