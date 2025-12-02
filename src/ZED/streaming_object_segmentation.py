import pyzed.sl as sl
import cv2
import numpy as np
import time
import torch
from ultralytics import SAM, YOLO

FRAME_RATE_LIMIT = 30  # e.g., 10 FPS. Set to None for max speed.
SAM_SCALE = 0.5  # Scale factor for SAM input (0.5 = 50% resolution, 4x faster)


def generate_distinct_colors(n):
    """Generate n visually distinct colors using HSV color space"""
    colors = []
    for i in range(n):
        hue = int(180 * i / n)  # Distribute hues evenly across spectrum
        color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
        colors.append(tuple(map(int, color)))
    return colors


def bbox_iou(bbox1, bbox2):
    """Calculate IoU between two bounding boxes (x1, y1, x2, y2)"""
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    
    if x1 >= x2 or y1 >= y2:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def draw_segments_on_frame(frame, sam_results, detected_bboxes, sam_scale=1.0, high_opacity=0.6, low_opacity=0.2):
    """
    Draw SAM segmentation masks on frame with different opacities
    
    Args:
        frame: Original frame
        sam_results: Results from SAM model
        detected_bboxes: List of detected object bounding boxes from ZED
        sam_scale: Scale factor used for SAM input (to rescale masks back)
        high_opacity: Opacity for segments that overlap with detected objects
        low_opacity: Opacity for all other segments
    """
    if sam_results is None or len(sam_results) == 0:
        return frame
    
    overlay = frame.copy()
    h, w = frame.shape[:2]
    
    # Get masks from SAM results
    if hasattr(sam_results[0], 'masks') and sam_results[0].masks is not None:
        masks = sam_results[0].masks.data.cpu().numpy()
        num_masks = len(masks)
        
        # Generate distinct colors for all segments
        colors = generate_distinct_colors(num_masks)
        
        for idx, mask in enumerate(masks):
            # Resize mask to original frame size (accounting for SAM scale)
            if sam_scale != 1.0 or mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            
            # Get bounding box of this mask
            coords = np.column_stack(np.where(mask > 0.5))
            if len(coords) == 0:
                continue
            
            mask_y1, mask_x1 = coords.min(axis=0)
            mask_y2, mask_x2 = coords.max(axis=0)
            mask_bbox = (mask_x1, mask_y1, mask_x2, mask_y2)
            
            # Check if this mask overlaps with any detected object
            overlaps_detected = False
            for det_bbox in detected_bboxes:
                if bbox_iou(mask_bbox, det_bbox) > 0.3:  # 30% IoU threshold
                    overlaps_detected = True
                    break
            
            # Choose opacity based on overlap
            opacity = high_opacity if overlaps_detected else low_opacity
            
            # Apply colored mask
            color = colors[idx]
            mask_binary = (mask > 0.5).astype(np.uint8)
            colored_mask = np.zeros_like(frame)
            colored_mask[mask_binary == 1] = color
            
            # Blend with overlay
            cv2.addWeighted(colored_mask, opacity, overlay, 1.0, 0, overlay)
    
    return overlay


def main():
    # Check GPU availability
    print("=" * 60)
    print("GPU DIAGNOSTICS")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        print(f"Current GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("WARNING: CUDA not available! Model will run on CPU (very slow)")
    print("=" * 60)
    
    # Load SAM model
    print("\nLoading SAM model...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    SAM_model = YOLO("SAM/yolo11m-seg.pt")  # load an official model
    # SAM_model = SAM("SAM/sam2.1_b.pt")
    SAM_model.to(device)  # Explicitly move to GPU
    print(f"SAM model loaded on: {device}")
    print("=" * 60)

    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS
    init_params.coordinate_units = sl.UNIT.METER
    init_params.sdk_verbose = 1
    init_params.depth_minimum_distance = 0.2  # 200mm minimum distance

    if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
        print("Failed to open ZED camera.")
        exit(1)

    # Object detection parameters
    obj_param = sl.ObjectDetectionParameters()
    obj_param.filtering_mode = sl.OBJECT_FILTERING_MODE.NMS3D_PER_CLASS
    obj_param.enable_tracking = True
    obj_param.enable_segmentation = False
    obj_param.detection_model = sl.OBJECT_DETECTION_MODEL.MULTI_CLASS_BOX_ACCURATE

    if obj_param.enable_tracking:
        positional_tracking_param = sl.PositionalTrackingParameters()
        zed.enable_positional_tracking(positional_tracking_param)

    if zed.enable_object_detection(obj_param) != sl.ERROR_CODE.SUCCESS:
        print("Failed to enable object detection.")
        zed.close()
        exit(1)

    runtime_params = sl.RuntimeParameters()
    obj_runtime_param = sl.ObjectDetectionRuntimeParameters()
    obj_runtime_param.detection_confidence_threshold = 50

    image_zed = sl.Mat()
    objects = sl.Objects()

    print("Press 'q' to quit, 's' to toggle SAM, '+'/'-' adjust interval, 'r' change resolution")
    last_time = time.time()
    sam_enabled = True
    sam_results = None
    sam_update_counter = 0
    SAM_UPDATE_INTERVAL = 15  # Update SAM every N frames (15 = ~2 FPS SAM with 30 FPS camera)
    gpu_verified = False  # Flag to verify GPU usage once
    current_sam_scale = SAM_SCALE
    
    # Performance tracking
    sam_inference_times = []
    frame_count = 0
    fps_start_time = time.time()
    
    while True:
        # Frame rate limiting - but don't wait if SAM is processing
        if FRAME_RATE_LIMIT and not (sam_enabled and sam_update_counter % SAM_UPDATE_INTERVAL == 0):
            now = time.time()
            elapsed = now - last_time
            min_interval = 1.0 / FRAME_RATE_LIMIT
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_time = time.time()

        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            frame_count += 1
            zed.retrieve_image(image_zed, sl.VIEW.LEFT)
            zed.retrieve_objects(objects, obj_runtime_param)
            frame = image_zed.get_data()
            
            # Convert RGBA to RGB for OpenCV display if needed
            if frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)

            # Clear and rebuild bounding box list
            current_bboxes = []
            current_obj_ids = []

            # --- Built-in ZED object detection (draw in green) ---
            if len(objects.object_list) > 0:
                for obj in objects.object_list:
                    bbox = obj.bounding_box_2d

                    if bbox is not None and len(bbox) == 4:
                        # Store bounding box as (x1, y1, x2, y2)
                        x1 = int(min(bbox[0][0], bbox[1][0], bbox[2][0], bbox[3][0]))
                        y1 = int(min(bbox[0][1], bbox[1][1], bbox[2][1], bbox[3][1]))
                        x2 = int(max(bbox[0][0], bbox[1][0], bbox[2][0], bbox[3][0]))
                        y2 = int(max(bbox[0][1], bbox[1][1], bbox[2][1], bbox[3][1]))
                        current_bboxes.append((x1, y1, x2, y2))
                        current_obj_ids.append(obj.id)

            # Run SAM segmentation periodically
            if sam_enabled and sam_update_counter % SAM_UPDATE_INTERVAL == 0:
                try:
                    inference_start = time.time()
                    
                    # Resize frame for faster SAM inference
                    if current_sam_scale != 1.0:
                        small_frame = cv2.resize(frame, None, fx=current_sam_scale, fy=current_sam_scale, 
                                                interpolation=cv2.INTER_LINEAR)
                        sam_results = SAM_model(small_frame, verbose=False)
                    else:
                        sam_results = SAM_model(frame, verbose=False)
                    
                    inference_time = (time.time() - inference_start) * 1000  # Convert to ms
                    sam_inference_times.append(inference_time)
                    
                    # Keep only last 10 measurements
                    if len(sam_inference_times) > 10:
                        sam_inference_times.pop(0)
                    
                    # Verify GPU usage once
                    if not gpu_verified and torch.cuda.is_available():
                        gpu_verified = True
                        print("\n" + "=" * 60)
                        print("GPU VERIFICATION AFTER FIRST INFERENCE")
                        print("=" * 60)
                        # Check model device
                        for name, param in SAM_model.model.named_parameters():
                            print(f"Model parameters on: {param.device}")
                            break
                        # Check GPU memory usage
                        print(f"GPU Memory Allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
                        print(f"GPU Memory Cached: {torch.cuda.memory_reserved(0) / 1e9:.2f} GB")
                        print(f"First inference time: {inference_time:.1f} ms")
                        print(f"SAM input resolution: {int(frame.shape[1]*current_sam_scale)}x{int(frame.shape[0]*current_sam_scale)}")
                        print(f"Expected SAM FPS: ~{1000/inference_time:.1f}")
                        print("=" * 60 + "\n")
                    
                except Exception as e:
                    print(f"SAM error: {e}")
                    sam_results = None
            
            sam_update_counter += 1

            # Draw SAM segments first (as background)
            if sam_enabled and sam_results is not None:
                frame = draw_segments_on_frame(frame, sam_results, current_bboxes, 
                                              sam_scale=current_sam_scale)

            # Draw ZED detection boxes on top
            if len(objects.object_list) > 0:
                for obj in objects.object_list:
                    bbox = obj.bounding_box_2d

                    if bbox is not None and len(bbox) == 4:
                        pts = np.array(bbox, np.int32).reshape((-1, 1, 2))
                        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                        label = str(obj.label)
                        conf = int(obj.confidence)
                        x, y = int(bbox[0][0]), int(bbox[0][1])
                        cv2.putText(frame, f"{label} ({conf}%) ID:{obj.id}", 
                                  (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Display status with FPS
            elapsed_time = time.time() - fps_start_time
            current_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            avg_sam_time = np.mean(sam_inference_times) if sam_inference_times else 0
            
            status_text = f"FPS: {current_fps:.1f} | SAM: {'ON' if sam_enabled else 'OFF'} (every {SAM_UPDATE_INTERVAL}f, scale:{current_sam_scale:.2f})"
            cv2.putText(frame, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if sam_enabled and avg_sam_time > 0:
                sam_res = f"{int(frame.shape[1]*current_sam_scale)}x{int(frame.shape[0]*current_sam_scale)}"
                sam_fps_text = f"SAM: {avg_sam_time:.0f}ms (~{1000/avg_sam_time:.1f}FPS) {sam_res} | Objs: {len(current_bboxes)}"
                cv2.putText(frame, sam_fps_text, (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            cv2.imshow("ZED Object Detection with SAM", frame)
            key = cv2.waitKey(1)
            if key & 0xFF == ord('q'):
                break
            elif key & 0xFF == ord('s'):  # Toggle SAM segmentation
                sam_enabled = not sam_enabled
                print(f"SAM segmentation {'enabled' if sam_enabled else 'disabled'}")
            elif key & 0xFF == ord('+') or key & 0xFF == ord('='):  # Increase interval (slower SAM updates)
                SAM_UPDATE_INTERVAL = min(SAM_UPDATE_INTERVAL + 5, 60)
                print(f"SAM update interval: every {SAM_UPDATE_INTERVAL} frames")
            elif key & 0xFF == ord('-') or key & 0xFF == ord('_'):  # Decrease interval (faster SAM updates)
                SAM_UPDATE_INTERVAL = max(SAM_UPDATE_INTERVAL - 5, 1)
                print(f"SAM update interval: every {SAM_UPDATE_INTERVAL} frames")
            elif key & 0xFF == ord('r'):  # Cycle through resolution scales
                scales = [0.25, 0.5, 0.75, 1.0]
                current_idx = scales.index(current_sam_scale) if current_sam_scale in scales else 1
                current_sam_scale = scales[(current_idx + 1) % len(scales)]
                gpu_verified = False  # Re-verify with new resolution
                sam_inference_times.clear()  # Clear old timing data
                print(f"SAM resolution scale: {current_sam_scale} ({int(frame.shape[1]*current_sam_scale)}x{int(frame.shape[0]*current_sam_scale)})")

    zed.disable_object_detection()
    zed.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()