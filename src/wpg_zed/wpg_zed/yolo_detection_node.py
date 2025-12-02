#!/usr/bin/env python3
"""
YOLO Detection Node - Simplified version using standard messages
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np
import json

from wpg_zed.yolo_utils import load_yoloe_model, detect_objects_yolo, get_detection_labels


class YOLODetectionNodeSimple(Node):
    def __init__(self):
        super().__init__('yolo_detection_node')
        
        # Declare parameters
        self.declare_parameter('model_path', 'yoloe-11l-seg.pt')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('visual_prompts_dir', 'visual_prompts')
        
        # Get parameters
        model_path = self.get_parameter('model_path').value
        self.conf_threshold = self.get_parameter('confidence_threshold').value
        prompts_dir = self.get_parameter('visual_prompts_dir').value
        
        # Load YOLO model
        self.get_logger().info(f'Loading YOLO model from: {model_path}')
        try:
            self.yolo_model = load_yoloe_model(model_path, prompts_dir)
            self.get_logger().info('YOLO model loaded successfully')
            
            # Log loaded visual prompts
            if (hasattr(self.yolo_model, 'visual_prompts') and 
                self.yolo_model.visual_prompts['labels']):
                labels = self.yolo_model.visual_prompts['labels']
                self.get_logger().info(f'Loaded {len(labels)} visual prompts: {labels}')
        except Exception as e:
            self.get_logger().error(f'Failed to load YOLO model: {e}')
            return
        
        # CV Bridge for image conversion
        self.bridge = CvBridge()
        
        # Subscriber to camera images
        self.image_sub = self.create_subscription(
            Image,
            '/zed/left/image_raw',
            self.image_callback,
            10
        )
        
        # Publishers (using simple String message for detections)
        self.detections_pub = self.create_publisher(
            String,
            '/yolo/detections_json',
            10
        )
        self.annotated_image_pub = self.create_publisher(
            Image,
            '/yolo/annotated_image',
            10
        )
        
        self.get_logger().info('YOLO detection node initialized (simplified mode)')
    
    def image_callback(self, msg):
        """Process incoming images and run YOLO detection"""
        try:
            # Convert ROS Image to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
            
            # Run YOLO detection
            results = detect_objects_yolo(
                cv_image,
                self.yolo_model,
                conf=self.conf_threshold,
                verbose=False
            )
            
            # Get labels
            labels = get_detection_labels(self.yolo_model)
            
            # Create annotated image and detection list
            annotated_image = cv_image.copy()
            detections = []
            
            # Process each detection result
            for r in results:
                if r.boxes is not None:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        
                        # Get label
                        if cls < len(labels):
                            label = labels[cls]
                        else:
                            label = f"class-{cls}"
                        
                        # Add to detections list
                        detections.append({
                            'label': label,
                            'confidence': conf,
                            'bbox': {
                                'x1': x1, 'y1': y1,
                                'x2': x2, 'y2': y2
                            }
                        })
                        
                        # Draw on annotated image
                        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        text = f'{label} {conf:.2f}'
                        cv2.putText(
                            annotated_image,
                            text,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2
                        )
            
            # Publish detections as JSON string
            detections_msg = String()
            detections_msg.data = json.dumps(detections)
            self.detections_pub.publish(detections_msg)
            
            # Publish annotated image
            annotated_msg = self.bridge.cv2_to_imgmsg(annotated_image, encoding='rgb8')
            annotated_msg.header = msg.header
            self.annotated_image_pub.publish(annotated_msg)
            
        except Exception as e:
            self.get_logger().error(f'Error in detection callback: {e}')


def main(args=None):
    rclpy.init(args=args)
    
    node = YOLODetectionNodeSimple()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
