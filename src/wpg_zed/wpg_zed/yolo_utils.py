"""
YOLO utilities for object detection with visual prompts.
Adapted from original streaming_obj_detection_yolo.py
"""
import cv2
import numpy as np
from ultralytics import YOLO, YOLOE
import logging
import os
import json

# Suppress Ultralytics logging spam
logging.getLogger('ultralytics').setLevel(logging.ERROR)


def load_yolo_model(model_path='yolov8n.pt'):
    """Load a YOLO model from the given path."""
    return YOLO(model_path)


def load_yoloe_model(model_path='yoloe-11l-seg.pt', prompts_dir='visual_prompts'):
    """
    Load a YOLOE model with visual prompts from disk.
    
    Args:
        model_path: Path to YOLO-E model file
        prompts_dir: Directory containing saved visual prompts
    
    Returns:
        YOLOE model instance with visual_prompts attribute
    """
    yoloe_model = YOLOE(model_path)

    # Initialize visual prompts storage
    yoloe_model.visual_prompts = {
        'bboxes': np.array([]),
        'cls': np.array([]),
        'labels': []  # Human-readable labels
    }
    
    # Create prompts directory if it doesn't exist
    if not os.path.exists(prompts_dir):
        os.makedirs(prompts_dir)
    
    # Load saved visual prompts from metadata file
    metadata_file = os.path.join(prompts_dir, "prompts_metadata.json")
    if os.path.exists(metadata_file):
        try:
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            
            # Reconstruct visual prompts from metadata
            if (metadata.get('bboxes') is not None and 
                metadata.get('labels') is not None and 
                metadata.get('cls') is not None):
                yoloe_model.visual_prompts['bboxes'] = np.array(
                    metadata['bboxes'], dtype=np.float32)
                yoloe_model.visual_prompts['cls'] = np.array(
                    metadata['cls'], dtype=np.int32)
                yoloe_model.visual_prompts['labels'] = metadata['labels']
                print(f"Loaded {len(metadata['labels'])} saved visual prompts")
        except Exception as e:
            print(f"Error loading visual prompts metadata: {e}")

    return yoloe_model


def detect_objects_yolo(frame, yolo_model, **kwargs):
    """
    Run YOLO detection on a frame.
    
    Args:
        frame: np.ndarray, BGR or RGB image
        yolo_model: loaded YOLO or YOLOE model
        **kwargs: Additional arguments to pass to model.predict()
    
    Returns:
        results: YOLO detection results object
    """
    # Convert frame format if needed
    if frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
    elif frame.shape[2] == 3:
        # Assume BGR, convert to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Check if this is a YOLOE model with visual prompts
    if (hasattr(yolo_model, 'visual_prompts') and 
        yolo_model.visual_prompts['bboxes'].size > 0):
        # Use visual prompts for detection
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
        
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


def get_detection_labels(yolo_model):
    """
    Get the list of detection labels from the model.
    
    Args:
        yolo_model: loaded YOLO or YOLOE model
    
    Returns:
        List of label strings
    """
    if hasattr(yolo_model, 'visual_prompts') and yolo_model.visual_prompts['labels']:
        return yolo_model.visual_prompts['labels']
    elif hasattr(yolo_model, 'names'):
        return list(yolo_model.names.values())
    else:
        return []
