import cv2
import numpy as np
from ultralytics import YOLO, YOLOE

# Suppress Ultralytics logging spam
import logging
logging.getLogger('ultralytics').setLevel(logging.ERROR)

def load_yolo_model(model_path='yolov8n.pt'):
    """Load a YOLO model from the given path."""
    return YOLO(model_path)

def load_yoloe_model(model_path='yoloe-11l-seg.pt'):
    """Load a YOLOE model from the given path."""

    yoloe_model = YOLOE(model_path)

    # Initialize visual prompts storage
    yoloe_model.visual_prompts = {
        'bboxes': np.array([]),
        'cls': np.array([]),
        'labels': []  # Human-readable labels
    }
    
    # Load saved visual prompts from metadata file
    import os
    import json
    
    prompts_dir = "visual_prompts"
    if not os.path.exists(prompts_dir):
        os.makedirs(prompts_dir)
    
    metadata_file = os.path.join(prompts_dir, "prompts_metadata.json")
    if os.path.exists(metadata_file):
        try:
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            
            # Reconstruct visual prompts from metadata
            if metadata.get('bboxes') is not None and metadata.get('labels') is not None and metadata.get('cls') is not None:
                yoloe_model.visual_prompts['bboxes'] = np.array(metadata['bboxes'], dtype=np.float32)
                yoloe_model.visual_prompts['cls'] = np.array(metadata['cls'], dtype=np.int32)
                yoloe_model.visual_prompts['labels'] = metadata['labels']
                print(f"Loaded {len(metadata['labels'])} saved visual prompts")
        except Exception as e:
            print(f"Error loading visual prompts metadata: {e}")

    return yoloe_model

def add_visual_prompt(model, image, bbox, label, save=True):
    """
    Add a visual prompt to the model.
    Args:
        model: The YOLOE model instance
        image: The full image (numpy array)
        bbox: Bounding box (x1, y1, x2, y2) of the object to use as prompt
        label: The label string for this prompt
        save: Whether to save the image crop to disk
    """
    import os
    
    x1, y1, x2, y2 = bbox
    
    # Save image crop if requested
    if save:
        prompts_dir = "visual_prompts"
        if not os.path.exists(prompts_dir):
            os.makedirs(prompts_dir)
        #crop = image[y1:y2, x1:x2].copy()
        crop = image.copy()
        cv2.imwrite(os.path.join(prompts_dir, f"{label}.jpg"), crop)
    
    # Add bbox and class ID to visual prompts
    # Reshape bboxes if empty
    if model.visual_prompts['bboxes'].size == 0:
        model.visual_prompts['bboxes'] = np.array([[x1, y1, x2, y2]], dtype=np.float32)
        model.visual_prompts['cls'] = np.array([len(model.visual_prompts['labels'])], dtype=np.int32)
    else:
        model.visual_prompts['bboxes'] = np.vstack([
            model.visual_prompts['bboxes'],
            np.array([[x1, y1, x2, y2]], dtype=np.float32)
        ])

        
        model.visual_prompts['cls'] = np.append(
            model.visual_prompts['cls'],
            len(model.visual_prompts['labels'])
        )
    
    model.visual_prompts['labels'].append(label)
    
    if save:
        # Save metadata to JSON file
        import json
        prompts_dir = "visual_prompts"
        metadata_file = os.path.join(prompts_dir, "prompts_metadata.json")
        
        metadata = {
            'bboxes': model.visual_prompts['bboxes'].tolist(),
            'cls': model.visual_prompts['cls'].tolist(),
            'labels': model.visual_prompts['labels']
        }
        
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Added and saved visual prompt: {label}")

def rename_visual_prompt(model, old_label, new_label):
    """
    Rename a visual prompt.
    Args:
        model: The YOLOE model instance
        old_label: Current label name
        new_label: New label name
    """
    import os
    import json
    
    prompts_dir = "visual_prompts"
    
    # Find the index of the old label
    if old_label not in model.visual_prompts['labels']:
        print(f"Error: Label '{old_label}' not found")
        return False
    
    idx = model.visual_prompts['labels'].index(old_label)
    
    # Update label in memory
    model.visual_prompts['labels'][idx] = new_label
    
    # Rename image file
    old_img_path = os.path.join(prompts_dir, f"{old_label}.jpg")
    new_img_path = os.path.join(prompts_dir, f"{new_label}.jpg")
    if os.path.exists(old_img_path):
        os.rename(old_img_path, new_img_path)
    
    # Save updated metadata
    metadata_file = os.path.join(prompts_dir, "prompts_metadata.json")
    metadata = {
        'bboxes': model.visual_prompts['bboxes'].tolist(),
        'cls': model.visual_prompts['cls'].tolist(),
        'labels': model.visual_prompts['labels']
    }
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Renamed '{old_label}' to '{new_label}'")
    return True

def merge_visual_prompts(model, labels_to_merge, new_label):
    """
    Merge multiple visual prompts into one class.
    All images are kept as multiple examples of the same class.
    Args:
        model: The YOLOE model instance
        labels_to_merge: List of label names to merge
        new_label: New label name for merged object
    """
    import os
    import json
    
    prompts_dir = "visual_prompts"
    
    # Validate all labels exist
    for label in labels_to_merge:
        if label not in model.visual_prompts['labels']:
            print(f"Error: Label '{label}' not found")
            return False
    
    # Get indices of labels to merge
    indices = [model.visual_prompts['labels'].index(label) for label in labels_to_merge]
    
    # Get the class ID of the first object (this will be the merged class ID)
    target_cls_id = model.visual_prompts['cls'][indices[0]]
    
    # Update all merged objects to have the same class ID and label
    for i, idx in enumerate(indices):
        model.visual_prompts['cls'][idx] = target_cls_id
        model.visual_prompts['labels'][idx] = new_label
        
        # Rename image files to include the new label
        # Keep them distinct by adding a suffix if needed
        old_img_path = os.path.join(prompts_dir, f"{labels_to_merge[i]}.jpg")
        if i == 0:
            # First one gets the clean name
            new_img_path = os.path.join(prompts_dir, f"{new_label}.jpg")
        else:
            # Others get numbered suffixes
            new_img_path = os.path.join(prompts_dir, f"{new_label}_{i}.jpg")
        
        if os.path.exists(old_img_path):
            os.rename(old_img_path, new_img_path)
    
    # Save updated metadata
    metadata_file = os.path.join(prompts_dir, "prompts_metadata.json")
    metadata = {
        'bboxes': model.visual_prompts['bboxes'].tolist(),
        'cls': model.visual_prompts['cls'].tolist(),
        'labels': model.visual_prompts['labels']
    }
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Merged {labels_to_merge} into '{new_label}' (kept all {len(labels_to_merge)} images as examples)")
    return True

def delete_visual_prompt(model, label):
    """
    Delete a visual prompt.
    Args:
        model: The YOLOE model instance
        label: Label name to delete
    """
    import os
    import json
    
    prompts_dir = "visual_prompts"
    
    # Find the index of the label
    if label not in model.visual_prompts['labels']:
        print(f"Error: Label '{label}' not found")
        return False
    
    idx = model.visual_prompts['labels'].index(label)
    
    # Remove image file
    img_path = os.path.join(prompts_dir, f"{label}.jpg")
    if os.path.exists(img_path):
        os.remove(img_path)
    
    # Remove from arrays
    model.visual_prompts['bboxes'] = np.delete(model.visual_prompts['bboxes'], idx, axis=0)
    model.visual_prompts['cls'] = np.delete(model.visual_prompts['cls'], idx)
    model.visual_prompts['labels'].pop(idx)
    
    # Renumber class IDs to be sequential
    if len(model.visual_prompts['cls']) > 0:
        unique_cls = np.unique(model.visual_prompts['cls'])
        for new_id, old_id in enumerate(unique_cls):
            model.visual_prompts['cls'][model.visual_prompts['cls'] == old_id] = new_id
    
    # Save updated metadata
    metadata_file = os.path.join(prompts_dir, "prompts_metadata.json")
    metadata = {
        'bboxes': model.visual_prompts['bboxes'].tolist(),
        'cls': model.visual_prompts['cls'].tolist(),
        'labels': model.visual_prompts['labels']
    }
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Deleted visual prompt: {label}")
    return True



def detect_objects_yolo(frame, yolo_model, **kwargs):
    """
    Run YOLO detection on a frame.
    Args:
        frame: np.ndarray, BGR or RGB image
        yolo_model: loaded YOLO or YOLOE model
    Returns:
        results: YOLO detection results object
    """
    # If frame is RGBA, convert to RGB
    if frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
    elif frame.shape[2] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Check if this is a YOLOE model with visual prompts
    if hasattr(yolo_model, 'visual_prompts') and yolo_model.visual_prompts['bboxes'].size > 0:
        # Use visual prompts for detection
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
        import sys
        import os
        
        visual_prompts = {
            'bboxes': yolo_model.visual_prompts['bboxes'],
            'cls': yolo_model.visual_prompts['cls']
        }
        
        # Set verbose=False by default to suppress repeated messages
        if 'verbose' not in kwargs:
            kwargs['verbose'] = False
        
        results = yolo_model.predict(
            frame,
            visual_prompts=visual_prompts,
            predictor=YOLOEVPSegPredictor,
            **kwargs
        )
    else:
        # Run standard YOLO detection
        results = yolo_model(frame, **kwargs)
    
    return results

# Example usage:
if __name__ == "__main__":
    # Load YOLOE model
    yoloe_model = load_yoloe_model("yoloe-11l-seg.pt")  # or select yoloe-11s/m-seg.pt for different sizes
    # Set text prompt to detect specific objects
    names = ["hand", "PCB"]
    yoloe_model.set_classes(names, yoloe_model.get_text_pe(names))

    # Example: read an image and run detection
    img = cv2.imread('test.jpg')
    # Convert BGR to RGB for YOLOE if necessary, though predict usually handles it
    if img.shape[2] == 3:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = img

    results = detect_objects_yolo(img_rgb, yoloe_model)
