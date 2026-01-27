import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np
from tf2_ros import Buffer, TransformListener
from scipy.spatial.transform import Rotation as R
import tf2_geometry_msgs

class PointCloudFreezer(Node):
    def __init__(self):
        super().__init__('point_cloud_freezer')
        
        # Subscriptions
        self.cloud_sub = self.create_subscription(
            PointCloud2,
            '/zed/zed_node/point_cloud/cloud_registered',
            self.cloud_callback,
            10)
            
        self.freeze_sub = self.create_subscription(
            Bool,
            '/wpg/freeze_cloud',
            self.freeze_callback,
            10)
            
        # Publisher
        self.cloud_viz_pub = self.create_publisher(PointCloud2, '/wpg/point_cloud_viz', 10)
        
        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # State
        self.freeze_active = False
        self.frozen_cloud = None
        self.last_live_cloud = None
        
        self.get_logger().info("Point Cloud Freezer Node Started")

    def freeze_callback(self, msg):
        if msg.data != self.freeze_active:
            self.freeze_active = msg.data
            if self.freeze_active:
                self.get_logger().info("Freezing point cloud. Transforming snapshot to lbr_link_0...")
                self.capture_and_transform_cloud()
            else:
                self.get_logger().info("Unfreezing point cloud. Resuming live stream.")
                self.frozen_cloud = None

    def capture_and_transform_cloud(self):
        if self.last_live_cloud is None:
            self.get_logger().warn("No live cloud available to freeze!")
            return

        try:
            # 1. Lookup transform from destination (lbr_link_0) to source (camera)
            # at the time the cloud was captured
            stamp = self.last_live_cloud.header.stamp
            frame_id = self.last_live_cloud.header.frame_id
            
            transform = self.tf_buffer.lookup_transform(
                'lbr_link_0',
                frame_id,
                stamp,
                timeout=rclpy.duration.Duration(seconds=0.1))
                
            # 2. Extract translation and rotation
            trans = transform.transform.translation
            rot = transform.transform.rotation
            
            r = R.from_quat([rot.x, rot.y, rot.z, rot.w])
            matrix = r.as_matrix()
            translation = np.array([trans.x, trans.y, trans.z])
            
            # 3. Read ONLY xyz points for transformation, but preserve ALL message data
            points = pc2.read_points_numpy(self.last_live_cloud, skip_nans=False, field_names=("x", "y", "z"))
            transformed_points = (matrix @ points.T).T + translation
            
            # 4. Create new cloud by copying original and replacing only the binary data for xyz
            # We use pc2.create_cloud with the original field definitions to preserve colors
            fields = self.last_live_cloud.fields
            
            # To preserve all fields (including RGB), we must ensure we provide a structured array
            # that matches the original fields or use a more efficient bitwise copy.
            # Recreating with full field list is the safest standard way.
            
            # Get original data as structured array
            orig_data = pc2.read_points(self.last_live_cloud, skip_nans=False)
            
            # Update xyz in the structured array
            # pc2 structures use named fields 'x', 'y', 'z'
            orig_data['x'] = transformed_points[:, 0]
            orig_data['y'] = transformed_points[:, 1]
            orig_data['z'] = transformed_points[:, 2]
            
            new_header = self.last_live_cloud.header
            new_header.frame_id = 'lbr_link_0'
            
            self.frozen_cloud = pc2.create_cloud(new_header, fields, orig_data)
            self.get_logger().info("Cloud transformed (fields preserved) and pinned to lbr_link_0.")
            
        except Exception as e:
            self.get_logger().error(f"Failed to transform cloud: {e}")
            self.frozen_cloud = self.last_live_cloud

    def cloud_callback(self, msg):
        self.last_live_cloud = msg
        
        if not self.freeze_active:
            # Relay live stream
            self.cloud_viz_pub.publish(msg)
        else:
            # Publish frozen snapshot
            if self.frozen_cloud:
                # Use the original snapshot stamp if possible to reduce jitter against TF
                # BUT RViz might complain if it's too old. 
                # We update it to 'now' but keeping it in lbr_link_0 which is stationary.
                self.frozen_cloud.header.stamp = self.get_clock().now().to_msg()
                self.cloud_viz_pub.publish(self.frozen_cloud)

def main(args=None):
    rclpy.init(args=args)
    node = PointCloudFreezer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
