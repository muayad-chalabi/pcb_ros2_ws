import pyzed.sl as sl
import cv2
import numpy as np
import time



# Set this to limit the framerate (in Hz). Set to None for unlimited.
FRAME_RATE_LIMIT = 30  # e.g., 10 FPS. Set to None for max speed.

# Global variables
current_depth_map = None
current_zdepth_map = None
camera_matrix = None
current_bboxes = []  # Store bounding boxes
current_obj_ids = []  # Store object IDs
selected_obj_id = None  # Store the selected object ID
selected_roi = None  # Store the selected ROI (x1, y1, x2, y2)
max_depth, min_depth = 3100, 50  # in mm
manual_bbox_start, manual_bbox_end = None, None
drawing = False  # True if mouse is drawing a box
prev_eigenvectors = None  # For stabilizing PCA eigenvectors
new_prompt_trigger = False # Flag to trigger visual prompt addition
selected_object_for_examples = None  # Object label to add examples to (None = create new objects)

def get_camera_matrix(calibration_parameters):
    fx = calibration_parameters.left_cam.fx
    fy = calibration_parameters.left_cam.fy
    cx = calibration_parameters.left_cam.cx
    cy = calibration_parameters.left_cam.cy

    camera_matrix = np.array([[fx, 0, cx],
                                [0, fy, cy],
                                [0, 0, 1]], dtype=np.float32)
    return camera_matrix

def transform_points(points, from_frame='camera', to_frame='world', pose=None):
    """
    Transform 3D points between camera and world frames (vectorized).
    
    Args:
        points: (H, W, 3) array of 3D points in meters
        from_frame: 'camera' or 'world'
        to_frame: 'camera' or 'world'
        transform_matrix: 4x4 transformation matrix from camera to world (from pose.pose_data())
    
    Returns:
        transformed_points: (H, W, 3) array of transformed 3D points
    """
    if from_frame == to_frame:
        return points.copy()
    
    if pose is None:
        raise ValueError("transform_matrix is required for frame transformation")
    
    # Extract transformation matrix manually
    translation = pose.get_translation().get()  # Returns [x, y, z]
    rotation = pose.get_rotation_matrix().r  # Returns 3x3 rotation matrix

    # Build 4x4 transformation matrix manually
    transform_cam_to_world = np.eye(4, dtype=np.float32)
    transform_cam_to_world[:3, :3] = np.array(rotation, dtype=np.float32).reshape(3, 3)
    transform_cam_to_world[:3, 3] = np.array(translation, dtype=np.float32)




    # Ensure it's a 4x4 matrix
    if transform_cam_to_world.shape != (4, 4):
        raise ValueError(f"transform_matrix must be 4x4, got shape {transform_cam_to_world.shape}")
    

    if points.shape[2] >= 3:
        points = points[..., :3]  # Take only first 3 channels (XYZ)
    else:
        raise ValueError(f"Expected at least 3 channels, got {original_shape[2]}")

    # Get original shape
    original_shape = points.shape
    h, w, _ = points.shape
    
    # Reshape to (N, 3) where N = H * W
    points_flat = points.reshape(-1, 3)  # Shape: (N, 3)
    
    # Add homogeneous coordinate (column of ones)
    ones = np.ones((points_flat.shape[0], 1))
    points_homogeneous = np.hstack([points_flat, ones])  # Shape: (N, 4)
    
    # Determine which transformation to use
    if from_frame == 'camera' and to_frame == 'world':
        #print("Transforming from camera to world frame")
        T = transform_cam_to_world
        #print(f"Transformation matrix:\n{T}")

    elif from_frame == 'world' and to_frame == 'camera':
        #print("Transforming from world to camera frame")
        T = np.linalg.inv(transform_cam_to_world)
        #print(f"Transformation matrix:\n{T}")

    else:
        raise ValueError(f"Invalid frame combination: {from_frame} -> {to_frame}")
    
    # Apply transformation: (4, 4) @ (N, 4).T = (4, N), then transpose to (N, 4)
    points_transformed_homogeneous = (T @ points_homogeneous.T).T  # Shape: (N, 4)

    # Extract 3D coordinates (drop homogeneous coordinate)
    points_transformed_flat = points_transformed_homogeneous[:, :3]  # Shape: (N, 3)
    
    # Debug prints
    # print(f"Original shape: {original_shape}")
    # print(f"Flattened shape: {points_flat.shape}")
    # print(f"Transformed flat shape: {points_transformed_flat.shape}")
    # print(f"Expected final shape: ({h}, {w}, 3)")
    
    # Reshape back to original shape
    points_transformed = points_transformed_flat.reshape(h, w, 3)
    
    # Reshape back to original shape
    points_transformed = points_transformed.reshape(h, w, 3)
    
    return points_transformed


def draw_pca_widget(frame, mean_cam, eigenvectors_cam, eigenvalues, roi, camera_matrix, scale=1, alpha=0.7):
    """
    Draw a semi-transparent PCA widget over the frame.
    Origin is at the projected PCA mean.
    Axes are scaled by eigenvalues.
    
    Args:
        frame: Image frame to draw on
        mean_cam: (3,) mean point in camera frame (meters)
        eigenvectors_cam: (3, 3) eigenvectors in camera frame (each row is a vector)
        eigenvalues: (3,) eigenvalues (variance along each axis)
        roi: (x1, y1, x2, y2) region of interest
        camera_matrix: 3x3 camera intrinsic matrix
        scale: Scale factor for arrow length
        alpha: Transparency of overlay
    """
    global prev_eigenvectors
    
    # Stabilize eigenvector directions (prevent flipping)
    if prev_eigenvectors is not None:
        for i in range(eigenvectors_cam.shape[1]):
            if np.dot(eigenvectors_cam[i], prev_eigenvectors[i]) < 0:
                eigenvectors_cam[i] = -eigenvectors_cam[i]
    prev_eigenvectors = eigenvectors_cam.copy()
    
    # Create overlay
    overlay = frame.copy()
    
    # Define axis colors (X=red, Y=green, Z=blue in camera frame)
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    
    # Normalize eigenvalues for scaling
    eigenvalues_norm = eigenvalues / np.max(eigenvalues)
    
    # Project mean point to image coordinates
    rvec = np.zeros((3, 1), dtype=np.float32)
    tvec = np.zeros((3, 1), dtype=np.float32)
    
    #mean_3d = mean_cam.reshape(1, 3).astype(np.float32)
    # origin_projected, _ = cv2.projectPoints(mean_3d, rvec, tvec, camera_matrix, None)
    # origin = tuple(origin_projected[0, 0].astype(int))

    x1, y1, x2, y2 = roi

    origin = (int((x1 + x2) / 2), int((y1 + y2) / 2))
    box_range = (int((x2 - x1)), int((y2 - y1)))

    
    # Draw each eigenvector
    for i in range(eigenvectors_cam.shape[1]):
        vec = eigenvectors_cam[i]
        length = eigenvalues_norm[i] * scale  *  max(box_range) #Scale by normalized eigenvalue
        
        # # End point of the arrow in 3D camera frame
        # end_point_3d = (mean_cam + vec * length).reshape(1, 3).astype(np.float32)
        
        # # Project to image coordinates
        # end_projected, _ = cv2.projectPoints(end_point_3d, rvec, tvec, camera_matrix, None)
        # end_point = tuple(end_projected[0, 0].astype(int))

        end_point = (int(length* vec[0] + origin[0]), int(length* vec[1] + origin[1]))
        
        # Draw arrow
        cv2.arrowedLine(overlay, origin, end_point, colors[i], 3, tipLength=0.3)
        
        # Label each axis
        label_pos = (end_point[0] + 10, end_point[1])
        cv2.putText(overlay, f"PC{i+1}", label_pos, 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[i], 2)
    
    # Draw origin point
    cv2.circle(overlay, origin, 5, (255, 255, 255), -1)
    
    # Add text info
    x1, y1, x2, y2 = roi
    info_text = f"Variance: {eigenvalues[0]:.4f}, {eigenvalues[1]:.4f}, {0:.4f}" # eigenvalues[2]
    cv2.putText(overlay, info_text, (x1 + 10, y1 + 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Blend overlay with original frame
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    return frame


def show_PCA(frame, pos_world, roi, pose, camera_matrix, mask =None):
    """
    Perform PCA on 3D points inside ROI (in world frame) and draw the result.
    
    Args:
        frame: Image to draw on
        pos_world: (H, W, 3) position map in world frame
        roi: (x1, y1, x2, y2) region of interest
        pose: ZED Pose object
        camera_matrix: 3x3 camera intrinsic matrix
    """
    if pos_world is None or roi is None:
        return frame
    
    x1, y1, x2, y2 = map(int, roi)
    
    # Validate ROI boundaries
    h, w = pos_world.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return frame
    
    if pos_world.shape[2] >= 3:
        pos_world = pos_world[..., :3]  # Take only first 3 channels (XYZ)
    else:
        raise ValueError(f"Expected at least 3 channels, got {pos_world.shape[2]}")
    
    # Extract ROI points in world frame
    roi_points_world = pos_world[y1:y2, x1:x2, :].reshape(-1, 3)
    
    # Filter invalid points
    mask_valid = np.isfinite(roi_points_world).all(axis=1) & (roi_points_world[:, 2] > 0)
    roi_points_world = roi_points_world[mask_valid]
    
    if len(roi_points_world) < 10:
        print("Not enough valid points for PCA")
        return frame
    
    # Remove background points (optional - keep points closer than median)
    z_values = roi_points_world[:, 2]
    median_z = np.median(z_values)
    max_z = np.max(z_values)
    delta = 0.01  # 50mm margin
    roi_points_world = roi_points_world[z_values < (max_z - delta)]

    #test: take only x and y
    roi_points_world = roi_points_world[:, 0:2]
    
    if len(roi_points_world) < 10:
        print("Not enough points after filtering")
        return frame
    
    # Subsample if too many points
    if len(roi_points_world) > 5000:
        indices = np.random.choice(len(roi_points_world), 5000, replace=False)
        roi_points_world = roi_points_world[indices]

    # normalize dimensions 1, -1
    #roi_points_world -= np.mean(roi_points_world, axis=0)
    #roi_points_world /= np.abs(np.max(roi_points_world, axis=0) - np.min(roi_points_world, axis=0))

    
    # Perform PCA in world frame
    mean_world, eigenvectors_world, eigenvalues = cv2.PCACompute2(
        roi_points_world.astype(np.float32), 
        mean=None
    )
    
    mean_world = mean_world.flatten()  # (3,)
    eigenvalues = eigenvalues.flatten()  # (3,)
    eigenvectors_world = eigenvectors_world  # (3, 3) - each row is an eigenvector
    
    # Transform mean and eigenvectors to camera frame for visualization
    # Transform mean point
    # mean_world_reshaped = mean_world.reshape(1, 1, 3)
    # mean_cam = transform_points(mean_world_reshaped, 
    #                             from_frame='world', 
    #                             to_frame='camera', 
    #                             pose=pose)
    # mean_cam = mean_cam.flatten()
    
    # Transform eigenvectors (treat as direction vectors, not points)
    # For direction vectors, we only apply rotation, not translation
    rotation_matrix = np.array(pose.get_rotation_matrix().r).reshape(3, 3)
    
    # Transform each eigenvector (apply only rotation)
    eigenvectors_cam = np.zeros_like(eigenvectors_world)
    # for i in range(3):
    #     # Invert rotation to go from world to camera
    #     eigenvectors_cam[i] = np.linalg.inv(rotation_matrix) @ eigenvectors_world[i]
    
    # Draw PCA widget
    frame = draw_pca_widget(frame, mean_world, eigenvectors_world, eigenvalues, 
                           roi, camera_matrix, alpha=0.7)
    
    return frame



def mouse_callback_depth(event, x, y, flags, param):
    """Callback function for mouse events on the depth map window"""
    global current_depth_map
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if current_depth_map is not None:
            # Get the depth value at the clicked position (in mm)
            depth_mm = current_depth_map[y, x]
            depth_m = depth_mm / 1000.0  # Convert to meters
            
            print(f"Click coordinates: x={x}, y={y}, z={depth_mm:.1f}mm ({depth_m:.3f}m)")

def mouse_callback_zdepth(event, x, y, flags, param):
    """Callback function for mouse events on the depth map window"""
    global current_zdepth_map
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if current_zdepth_map is not None:
            # Get the zdepth value at the clicked position (in m)
            depth_m = current_zdepth_map[y, x]
            depth_mm = depth_m * 1000.0  # Convert to mm
            
            print(f"Click coordinates: x={x}, y={y}, z={depth_mm:.1f}mm ({depth_m:.3f}m)")

def mouse_callback_detection(event, x, y, flags, param):
    """Callback function for mouse events on the detection window"""
    global current_bboxes, selected_roi, drawing, manual_bbox_start, manual_bbox_end, selected_obj_id, new_prompt_trigger
    
    if event == cv2.EVENT_LBUTTONDOWN:
        # Start drawing or check for bbox click
        # First check if click is inside any existing bounding box
        clicked_bbox = False
        for i, bbox in enumerate(current_bboxes):
            x1, y1, x2, y2 = bbox
            if x1 <= x <= x2 and y1 <= y <= y2:
                selected_roi = bbox
                print(f"Selected detected ROI: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
                clicked_bbox = True
                selected_obj_id = current_obj_ids[i]
                break
        
        # If didn't click on existing bbox, start drawing a new one
        if not clicked_bbox:
            drawing = True
            manual_bbox_start = (x, y)
            manual_bbox_end = (x, y)
    
    elif event == cv2.EVENT_MOUSEMOVE:
        # Update the end point while dragging
        if drawing:
            manual_bbox_end = (x, y)
    
    elif event == cv2.EVENT_LBUTTONUP:
        # Finish drawing
        if drawing:
            drawing = False
            manual_bbox_end = (x, y)
            
            # Create the ROI from the drawn box
            x1 = min(manual_bbox_start[0], manual_bbox_end[0])
            y1 = min(manual_bbox_start[1], manual_bbox_end[1])
            x2 = max(manual_bbox_start[0], manual_bbox_end[0])
            y2 = max(manual_bbox_start[1], manual_bbox_end[1])
            
            # Only set ROI if the box has some size
            if abs(x2 - x1) > 5 and abs(y2 - y1) > 5:
                selected_roi = (x1, y1, x2, y2)
                selected_obj_id = None  # Clear selected object ID when manual ROI is set
                new_prompt_trigger = True
                print(f"Selected manual ROI: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
            else:
                print("Box too small, ignoring")
            
            # Reset drawing state
            manual_bbox_start = None
            manual_bbox_end = None


def show_depth_image(depth_image, roi=None):
    """
    Display depth image, optionally restricted to an ROI.
    
    Args:
        depth_image: Full depth map (uint16, in mm)
        roi: Tuple of (x1, y1, x2, y2) for the region of interest, or None for full image
    """
    global current_depth_map, max_depth, min_depth
    
    if depth_image is not None:
        # Store the current depth map for the mouse callback
        current_depth_map = depth_image
        
        # Extract ROI if specified
        if roi is not None:

            x1, y1, x2, y2 = roi
            # Ensure coordinates are within bounds
            h, w = depth_image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            # Crop the depth image to ROI
            depth_to_display = depth_image[y1:y2, x1:x2]
        else:
            depth_to_display = depth_image
        
        # Visualization: focus on 100–1100 mm range
        try:
            min_depth_mm = max(min_depth, np.min(depth_to_display[depth_to_display > 0]))
            max_depth_mm = min(max_depth, np.max(depth_to_display))

        except ValueError:
            min_depth_mm = min_depth
            max_depth_mm = max_depth

        depth_display_16 = np.clip(depth_to_display, min_depth_mm, max_depth_mm)
        depth_display_16 = ((depth_display_16 - min_depth_mm) / (max_depth_mm - min_depth_mm) * 65535).astype(np.uint16)
        
        # Set up the mouse callback
        cv2.imshow("ZED Depth 16bit", depth_display_16)
        cv2.setMouseCallback("ZED Depth 16bit", mouse_callback_depth)
        
        
def show_world_z_pos(pos_map_data, roi=None):
    """
    Display Z position from world coordinates (XYZ map).
    
    Args:
        pos_map_data: Full position map (XYZ, in meters or mm depending on ZED settings)
        roi: Tuple of (x1, y1, x2, y2) for the region of interest, or None for full image
    """
    global max_depth, min_depth, current_zdepth_map

    if pos_map_data is not None:
        # Extract Z channel (index 2)
        x_pos = pos_map_data[:, :, 0]  # X position (not used here)
        y_pos = pos_map_data[:, :, 1]  # Y position (not used here)
        z_pos = pos_map_data[:, :, 2]  # Z position

        #calculate distance from camera
        distance = np.sqrt(x_pos**2 + y_pos**2 + z_pos**2)


        # Store the current Z depth map for the mouse callback
        current_zdepth_map = z_pos
        
        # Extract ROI if specified
        if roi is not None:
            x1, y1, x2, y2 = roi
            # Ensure coordinates are within bounds
            h, w = z_pos.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            # Crop the Z position to ROI
            z_to_display = z_pos[y1:y2, x1:x2]
        else:
            z_to_display = z_pos
        
        # Filter out invalid values (NaN, inf, or very large values)
        valid_mask = np.isfinite(z_to_display) & (abs(z_to_display) > 0)
        
        if np.any(valid_mask):
            # Convert to mm if data is in meters (typical for XYZ map)
            # ZED XYZ map is usually in meters, so multiply by 1000
            z_to_display_mm = z_to_display * 1000  # Convert m to mm
            
            # Get min/max from valid values only
            min_z_mm = max(min_depth, np.min(z_to_display_mm[valid_mask]))
            max_z_mm = min(max_depth, np.max(z_to_display_mm[valid_mask]))
            
            # Clip and normalize for visualization
            z_display_16 = np.clip(z_to_display_mm, min_z_mm, max_z_mm)
            z_display_16 = ((z_display_16 - min_z_mm) / (max_z_mm - min_z_mm) * 65535).astype(np.uint16)
            
            cv2.imshow("ZED World Z Position", z_display_16)
            cv2.setMouseCallback("ZED World Z Position", mouse_callback_zdepth)
        else:
            print("No valid Z position data to display")
        

def show_planes(zed, N_planes=2, grid_size=10):
    runtime_params = sl.RuntimeParameters()
    image_zed = sl.Mat()
    planes_data = []

    # Enable positional tracking, which is required for plane detection
    positional_tracking_parameters = sl.PositionalTrackingParameters()
    zed.enable_positional_tracking(positional_tracking_parameters)

    while zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
        # Retrieve the image
        zed.retrieve_image(image_zed, sl.VIEW.LEFT)
        frame = image_zed.get_data().copy()

        # Get image dimensions
        height, width, _ = frame.shape

        # Sample points in a grid
        for y in range(0, height, grid_size):
            for x in range(0, width, grid_size):
                if x >= width or y >= height:
                    continue
                coord = (x, y) # Use a tuple for coordinates

                plane = sl.Plane()
                # find_plane_at_hit returns a status code and fills the plane object
                find_plane_status = zed.find_plane_at_hit(coord, plane)
                
                if find_plane_status == sl.ERROR_CODE.SUCCESS:
                    # Get the plane's boundaries in the 2D image frame
                    # get_bounds() returns a list of 4 sl.float2 points
                    bounds = plane.get_bounds()
                    # Use number of boundary points (always 4) or estimate area differently.
                    # For simplicity, we can use the plane's dimensions in 3D space
                    # However, since we want a 2D mask, the bounds are essential.
                    # Let's use the plane's pose and dimensions to calculate a proxy for size.
                    
                    # A simple proxy: estimate area from 2D pixel bounds (approximate)
                    if len(bounds) == 4:
                        # Convert bounds to a numpy array for min/max calculation
                        bounds_np = np.array([(p[0], p[1]) for p in bounds])
                        min_x, min_y = np.min(bounds_np, axis=0)
                        max_x, max_y = np.max(bounds_np, axis=0)
                        area_proxy = (max_x - min_x) * (max_y - min_y)
                    else:
                        area_proxy = 0

                    planes_data.append((area_proxy, plane, frame.copy()))

        if len(planes_data) >= N_planes * 10: 
            break
            
    # Sort the planes by the area proxy (largest first)
    planes_data = sorted(planes_data, key=lambda x: x[0], reverse=True)[:N_planes] 

    # Draw the N largest planes on the frame
    for idx, (area_proxy, plane, frame) in enumerate(planes_data):
        # Get the 2D boundary points for the mask
        bounds = plane.get_bounds()
        
        # Convert the sl.float2 points to a format OpenCV can use (numpy int array)
        points = np.array([(int(p[0]), int(p[1])) for p in bounds], dtype=np.int32)
        mask_np = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
        
        # Fill the polygon defined by the boundary points in the mask
        # points needs to be reshaped to [1, N_points, 2] for cv2.fillPoly
        cv2.fillPoly(mask_np, [points], 255) 

        # Create a color for the plane visualization
        color = (0, 255 - idx * 50, 50 + idx * 50, 1)
        
        # Create a colored overlay of the same shape as the frame
        color_mask = np.zeros_like(frame)
        
        # Apply the color to the color_mask where mask_np is white (255)
        # This works because mask_np is single channel, color_mask is 3 channels
        color_mask[mask_np > 0] = color
        
        # Blend the color mask with the original frame
        alpha = 0.1
        frame = cv2.addWeighted(color_mask, alpha, frame, 1 - alpha, 0)
        
        cv2.putText(frame, f"Plane {idx+1} (Size proxy: {area_proxy:.2f})", (10, 30 + idx * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("ZED Plane", frame)

    



def main():
    global current_bboxes, selected_roi, selected_obj_id, current_obj_ids, camera_matrix, new_prompt_trigger

    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS
    init_params.coordinate_units = sl.UNIT.METER
    init_params.sdk_verbose = 1
    init_params.depth_minimum_distance = 0.2  # 200mm minimum distance

    if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
        print("Failed to open ZED camera.")
        exit(1)

    #object detection parameters
    obj_param = sl.ObjectDetectionParameters()
    obj_param.filtering_mode = sl.OBJECT_FILTERING_MODE.NMS3D_PER_CLASS
    obj_param.enable_tracking = True
    obj_param.enable_segmentation = True
    obj_param.detection_model = sl.OBJECT_DETECTION_MODEL.MULTI_CLASS_BOX_ACCURATE


    if obj_param.enable_tracking:
        positional_tracking_param = sl.PositionalTrackingParameters()
        zed.enable_positional_tracking(positional_tracking_param)

    if zed.enable_object_detection(obj_param) != sl.ERROR_CODE.SUCCESS:
        print("Failed to enable object detection.")
        zed.close()
        exit(1)

    cam_info = zed.get_camera_information()
    calibration_parameters = cam_info.camera_configuration.calibration_parameters
    camera_matrix = get_camera_matrix(calibration_parameters)

    runtime_params = sl.RuntimeParameters()
    obj_runtime_param = sl.ObjectDetectionRuntimeParameters()
    obj_runtime_param.detection_confidence_threshold = 50
    # Limit detection to specific classes: 'Electronics' and 'Person'
    #obj_runtime_param.object_class_filter = [sl.OBJECT_CLASS.ELECTRONICS] #, sl.OBJECT_CLASS.PERSON]
    

    image_zed = sl.Mat()
    objects = sl.Objects()

    cv2.namedWindow("ZED Object Detection")
    cv2.setMouseCallback("ZED Object Detection", mouse_callback_detection)

    print("Press 'q' to quit.")
    last_time = time.time()
    while True:
        if FRAME_RATE_LIMIT:
            now = time.time()
            elapsed = now - last_time
            min_interval = 1.0 / FRAME_RATE_LIMIT
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_time = time.time()

        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            zed.retrieve_image(image_zed, sl.VIEW.LEFT)
            zed.retrieve_objects(objects, obj_runtime_param)
            frame = image_zed.get_data()
            # Convert RGBA to BGR for OpenCV display if needed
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
                        pts = np.array(bbox, np.int32).reshape((-1, 1, 2))
                        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                        label = str(obj.label)
                        conf = int(obj.confidence)
                        x, y = int(bbox[0][0]), int(bbox[0][1])
                        cv2.putText(frame, f"{label} ({conf}%) ID:{obj.id}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                        

                        # Store bounding box as (x1, y1, x2, y2)
                        x1 = int(min(bbox[0][0], bbox[1][0], bbox[2][0], bbox[3][0]))
                        y1 = int(min(bbox[0][1], bbox[1][1], bbox[2][1], bbox[3][1]))
                        x2 = int(max(bbox[0][0], bbox[1][0], bbox[2][0], bbox[3][0]))
                        y2 = int(max(bbox[0][1], bbox[1][1], bbox[2][1], bbox[3][1]))
                        current_bboxes.append((x1, y1, x2, y2))
                        current_obj_ids.append(obj.id)

                        # Draw the manual bounding box being drawn (in yellow)
                        if manual_bbox_start is not None and manual_bbox_end is not None:
                            cv2.rectangle(frame, manual_bbox_start, manual_bbox_end, (0, 255, 255), 2)


                        if obj.id == selected_obj_id:
                            #print(f"✓ Selected Object ID: {obj.id}")
                            selected_roi = (x1, y1, x2, y2)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Highlight selected object in blue

                        # Draw segmentation mask if available
                        if obj.mask.is_init():
                            mask_data = obj.mask.get_data()  # Binary mask (uint8)
                            
                            # Draw the mask on the frame
                            #
                            # frame = draw_mask_on_frame(frame, mask_data, roi=(x1, y1, x2, y2))





            # --- YOLO detection (draw in red) ---
            # Uncomment and adapt this section if using YOLO
            try:
                from streaming_obj_detection_yolo import load_yoloe_model, detect_objects_yolo, add_visual_prompt
                if not hasattr(main, 'yolo_model'):
                    main.yolo_model = load_yoloe_model('yoloe-11l-seg.pt')
                yolo_results = detect_objects_yolo(frame, main.yolo_model, verbose=False)
                for r in yolo_results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        
                        # Get label from visual prompts if available
                        if hasattr(main.yolo_model, 'visual_prompts') and cls < len(main.yolo_model.visual_prompts['labels']):
                            label = main.yolo_model.visual_prompts['labels'][cls]
                        else:
                            label = main.yolo_model.names.get(cls, f"class-{cls}")
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,0,255), 2)
                        cv2.putText(frame, f'{label} {conf:.2f}', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                        
                        # Store YOLO bounding boxes too
                        current_bboxes.append((x1, y1, x2, y2))
                        current_obj_ids.append(None)

                # Check for new manual ROI to add as visual prompt
                if new_prompt_trigger and selected_roi is not None:
                    x1, y1, x2, y2 = selected_roi
                    # Ensure coordinates are within frame bounds
                    h, w = frame.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    if x2 > x1 and y2 > y1:
                        # Check if we're adding to an existing object or creating a new one
                        if selected_object_for_examples is not None:
                            # Add as example to existing object
                            label = selected_object_for_examples
                            print(f"Adding example to '{label}'")
                        else:
                            # Generate a generic label for new object
                            label = f"object-{len(main.yolo_model.visual_prompts['labels']) + 1}"
                            print(f"Creating new object: {label}")
                        
                        # Add visual prompt with full frame and bbox
                        add_visual_prompt(main.yolo_model, frame, (x1, y1, x2, y2), label)
                        print(f"Visual prompt added: {label}")
                    
                    new_prompt_trigger = False

            except Exception as e:
                print(f"Error in YOLO/Prompting: {e}")
                pass

            # Retrieve and display depth map
            depth_map = sl.Mat()
            zed.retrieve_measure(depth_map, sl.MEASURE.DEPTH_U16_MM)
            depth_image = depth_map.get_data()  # uint16, in mm
            
            # Show depth image with selected ROI (if any)
            show_depth_image(depth_image, roi=selected_roi)

            # Retrieve and display positions
            pos_map = sl.Mat()
            zed.retrieve_measure(pos_map, sl.MEASURE.XYZ)
            pos = pos_map.get_data()  

            # Get current camera pose
            pose = sl.Pose()
            zed.get_position(pose, sl.REFERENCE_FRAME.WORLD)
            transform_cam_to_world = pose.pose_data()

            # # Transform all points at once
            # pos = transform_points(pos, 
            #                             from_frame='camera', 
            #                             to_frame='world', 
            #                             pose=pose)

            # # 2. Transform back from world to camera
            # pos = transform_points(pos, 
            #                                 from_frame='world', 
            #                                 to_frame='camera', 
            #                                 pose=pose)

            

            show_world_z_pos(pos, roi=selected_roi)


            frame = show_PCA(frame, pos, roi=selected_roi, pose=pose, camera_matrix=camera_matrix)

            cv2.imshow("ZED Object Detection", frame)
            key = cv2.waitKey(1)
            if key & 0xFF == ord('q'):
                break
            elif key & 0xFF == ord('r'):  # Press 'r' to reset ROI
                selected_roi = None
                selected_obj_id = None
                print("ROI reset - showing full depth map")
            elif key & 0xFF == ord('n'):  # Press 'n' to rename an object
                if hasattr(main, 'yolo_model') and main.yolo_model.visual_prompts['labels']:
                    print("\nAvailable objects:")
                    for i, label in enumerate(main.yolo_model.visual_prompts['labels']):
                        print(f"  {i+1}. {label}")
                    old_label = input("Enter object name to rename: ").strip()
                    new_label = input("Enter new name: ").strip()
                    if old_label and new_label:
                        from streaming_obj_detection_yolo import rename_visual_prompt
                        rename_visual_prompt(main.yolo_model, old_label, new_label)
                else:
                    print("No visual prompts to rename")
            elif key & 0xFF == ord('m'):  # Press 'm' to merge objects
                if hasattr(main, 'yolo_model') and len(main.yolo_model.visual_prompts['labels']) >= 2:
                    print("\nAvailable objects:")
                    for i, label in enumerate(main.yolo_model.visual_prompts['labels']):
                        print(f"  {i+1}. {label}")
                    labels_str = input("Enter object names to merge (comma-separated): ").strip()
                    new_label = input("Enter new merged name: ").strip()
                    if labels_str and new_label:
                        labels_to_merge = [l.strip() for l in labels_str.split(',')]
                        from streaming_obj_detection_yolo import merge_visual_prompts
                        merge_visual_prompts(main.yolo_model, labels_to_merge, new_label)
                else:
                    print("Need at least 2 visual prompts to merge")
            elif key & 0xFF == ord('d'):  # Press 'd' to delete an object
                if hasattr(main, 'yolo_model') and main.yolo_model.visual_prompts['labels']:
                    print("\nAvailable objects:")
                    for i, label in enumerate(main.yolo_model.visual_prompts['labels']):
                        print(f"  {i+1}. {label}")
                    label_to_delete = input("Enter object name to delete: ").strip()
                    if label_to_delete:
                        confirm = input(f"Are you sure you want to delete '{label_to_delete}'? (y/n): ").strip().lower()
                        if confirm == 'y':
                            from streaming_obj_detection_yolo import delete_visual_prompt
                            delete_visual_prompt(main.yolo_model, label_to_delete)
                else:
                    print("No visual prompts to delete")

    zed.disable_object_detection()
    zed.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
