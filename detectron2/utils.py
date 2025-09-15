import os
import cv2
import json
import numpy as np
import random


def get_labelme_dataset_function(labelme_directory, class_labels, split='train', train_split=0.8, seed=42):
    """
    Get dataset function with train/validation split.
    
    Args:
        labelme_directory: Directory containing labelme JSON files
        class_labels: List of class labels
        split: 'train' or 'val' to get training or validation set
        train_split: Fraction of data to use for training (default 0.8)
        seed: Random seed for reproducible splits
    """
    def dataset_function():
        return labelme_directory_to_detectron_dataset(labelme_directory, class_labels, split, train_split, seed)
    return dataset_function


def get_labelme_dataset_function_legacy(labelme_directory, class_labels):
    """Legacy function for backward compatibility"""
    def dataset_function():
        return labelme_directory_to_detectron_dataset(labelme_directory, class_labels, split=None)
    return dataset_function


def labelme_directory_to_detectron_dataset(directory, class_labels, split=None, train_split=0.8, seed=42):
    files = os.listdir(directory)
    json_files = [f for f in files if f.endswith('.json')]
    
    # Sort for reproducible results
    json_files.sort()
    
    # Split data if requested
    if split is not None:
        random.seed(seed)
        random.shuffle(json_files)
        
        train_size = int(len(json_files) * train_split)
        if split == 'train':
            json_files = json_files[:train_size]
        elif split == 'val':
            json_files = json_files[train_size:]
        else:
            raise ValueError("split must be 'train', 'val', or None")
    
    images = []
    classes = []
    for filename in json_files:
        path = os.path.join(directory, filename)
        file_base = path.split('.json')[0]
        with open(path, 'rt') as f:
            data = json.load(f)

        # Get the image path from the JSON file
        image_path = data.get('imagePath', '')
        image_full_path = None
        
        # Try multiple possible locations for the image
        possible_paths = []
        
        if image_path.startswith('../'):
            # Handle relative paths - resolve them relative to the JSON file directory
            possible_paths.append(os.path.normpath(os.path.join(directory, image_path)))
        elif os.path.isabs(image_path):
            # Absolute path
            possible_paths.append(image_path)
        else:
            # Just a filename - try multiple directories
            possible_paths.extend([
                os.path.join(directory, image_path),  # Same directory as JSON
                os.path.normpath(os.path.join(directory, "..", "unlabeled_training_images", image_path)),  # ../unlabeled_training_images/
                os.path.normpath(os.path.join(directory, "..", "unlabeled_images_2", image_path)),  # ../unlabeled_images_2/
            ])
        
        # Find the first existing image file
        for path in possible_paths:
            if os.path.exists(path):
                image_full_path = path
                break
        
        # Check if we found the image file
        if image_full_path is None:
            print(f"Warning: Image file not found in any of these locations: {possible_paths}")
            continue

        annotations = []

        for shape in data['shapes']:
            if shape['label'] not in classes:
                classes.append(shape['label'])
            points = np.array(shape['points'], dtype=np.float32)
            ((cx, cy), (w, h), a) = cv2.minAreaRect(points)

            if w < h:
                h_temp = h
                h = w
                w = h_temp
                a += 90

            a = (360 - a) % 360  # ccw [0, 360]

            # Clamp to [0, 90] and [270, 360]
            if (a > 90) and (a <= 180):
                a -= 180
            elif (a > 180) and (a < 270):
                a -= 180

            # Clamp to [-180, 180]
            if a > 180:
                a -= 360

            annotations.append({
                "bbox_mode": 4,  # Oriented bounding box (cx, cy, w, h, a)
                "category_id": class_labels.index(shape['label']),
                "bbox": (cx, cy, w, h, a)
            })

        # Extract image number from filename for ID
        try:
            image_number = filename.split('.')[0]
            # Try to convert to int, if it fails use hash of filename
            try:
                image_id = int(image_number)
            except ValueError:
                image_id = hash(image_number) % (10**8)  # Use hash if filename is not numeric
        except:
            image_id = hash(filename) % (10**8)
        
        images.append({
            "id": image_id,
            "file_name": image_full_path,
            "height": data['imageHeight'],
            "width": data['imageWidth'],
            "annotations": annotations
        })
    return images
