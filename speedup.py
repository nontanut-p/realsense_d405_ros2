#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
import tf2_ros
from tf2_ros import TransformBroadcaster
import numpy as np
from scipy.spatial.transform import Rotation as R
import struct
import pyrealsense2 as rs
import threading
import time

class RealSenseDirectTransformer(Node):
    def __init__(self):
        super().__init__('realsense_direct_transformer')
    
        # Publishers
        self.transformed_pc_pub = self.create_publisher(
            PointCloud2, 
            '/realsense/transformed_pointcloud', 
            10
        )
        
        self.raw_pc_pub = self.create_publisher(
            PointCloud2, 
            '/realsense/raw_pointcloud', 
            10
        )
        
        # Subscriber for FAST-LIO odometry
        self.odom_sub = self.create_subscription(
            Odometry,
            '/Odometry',  # FAST-LIO odometry topic
            self.odometry_callback,
            10
        )
        
        self.time_spend = 0
        # TF broadcaster
        self.tf_broadcaster = TransformBroadcaster(self)
        
        # Storage for latest odometry
        self.latest_odom = None
        self.max_points = 500000
        self.data_buffer = bytearray(self.max_points *2)
        # RealSense to LiDAR transformation (static)
        # RealSense is 10cm forward (x), 10cm below (z) relative to LiDAR
        self.realsense_to_lidar = np.array([
            [0.0, -1.0, 0.0, -0.10],  # 10cm forward
            [1.0, 0.0, 0.0, 0.00],  # same y
            [0.0, 0.0, 1.0, -0.10], # 10cm below
            [0.0, 0.0, 0.0, 1.0]
        ])
        
        # RealSense pipeline
        self.pipeline = None
        self.config = None
        self.align = None
        self.running = False
        
        # Initialize RealSense
        self.init_realsense()
        
        # Start RealSense capture thread
        self.capture_thread = threading.Thread(target=self.capture_loop)
        self.capture_thread.daemon = True
        self.running = True
        self.capture_thread.start()
        
        # Create timer to publish static transform
        self.timer = self.create_timer(0.1, self.publish_static_transform)
        
        self.get_logger().info("RealSense Direct Transformer initialized")
        self.get_logger().info("Publishing raw pointcloud to: /realsense/raw_pointcloud")
        self.get_logger().info("Publishing transformed pointcloud to: /realsense/transformed_pointcloud")
        self.get_logger().info("Subscribed to: /Odometry")

    def init_realsense(self):
        """Initialize RealSense camera"""
        try:
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            
            # Get device product line for setting a supporting resolution
            pipeline_wrapper = rs.pipeline_wrapper(self.pipeline)
            pipeline_profile = self.config.resolve(pipeline_wrapper)
            device = pipeline_profile.get_device()
            device_product_line = str(device.get_info(rs.camera_info.product_line))
            
            self.get_logger().info(f"Connected to {device_product_line}")
            
            # Configure streams
            # For D405, use appropriate resolution
            if "D400" in device_product_line:
                # D405 supports up to 848x480
                self.config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
                self.config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
            else:
                # Fallback resolution
                self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
                self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            
            # Start streaming
            profile = self.pipeline.start(self.config)
            
            # Get depth scale
            depth_sensor = profile.get_device().first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()
            self.get_logger().info(f"Depth Scale is: {self.depth_scale}")
            
            # Create align object to align depth to color
            align_to = rs.stream.color
            self.align = rs.align(align_to)
            
            # Create point cloud object
            self.pc = rs.pointcloud()
            
            self.get_logger().info("RealSense camera initialized successfully")
            
        except Exception as e:
            self.get_logger().error(f"Failed to initialize RealSense: {str(e)}")
            raise

    def capture_loop(self):
        """Main capture loop running in separate thread"""
        while self.running and rclpy.ok():
            try:
                start = time.time() * 1000

                # Wait for frames
                frames = self.pipeline.wait_for_frames(timeout_ms=1000)
                
                # Align depth frame to color frame
                aligned_frames = self.align.process(frames)
                depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()
                
                if not depth_frame or not color_frame:
                    continue
                
                # Generate point cloud
                self.pc.map_to(color_frame)
                points = self.pc.calculate(depth_frame)
                
                # Convert to numpy array
                vertices = np.asanyarray(points.get_vertices()).view(np.float32).reshape(-1, 3)
                
                # Filter out invalid points (zeros and very far points)
                valid_mask = (vertices[:, 2] > 0) & (vertices[:, 2] < 0.10)  # Max 5m depth
                valid_points = vertices[valid_mask]
                   
                if len(valid_points) > 0:
                    # Get current timestamp
                    
                    current_time = self.get_clock().now().to_msg()
                
                    valid_points[:, 2] *= -1
                    valid_points[:, 0] *= -1
                    # valid_points[:, [0,2]] *=1
                    # Publish raw point cloud

                    raw_msg = self.create_pointcloud_msg(valid_points, current_time, 'camera_link')
                        
                    self.raw_pc_pub.publish(raw_msg)
                    end_time = time.time() * 1000
                    self.time_spend = self.time_spend + 1
                    if end_time - start   <= 200 : 
                        time_sleep = 200 - (end_time - start)
                        time.sleep(time_sleep / 1000 )
                        print("sleep : ",time_sleep, self.time_spend)
                        
                    # print(end_time - start , "total time consume")
                    
                    # Transform and publish if odometry available
                    if self.latest_odom is not None:
                        transformed_points = self.transform_points_to_map(valid_points)
                        transformed_msg = self.create_pointcloud_msg(
                            transformed_points, current_time, 'camera_init'
                        )
                        self.transformed_pc_pub.publish(transformed_msg)
                
            except Exception as e:
                if self.running:  # Only log if we're supposed to be running
                    self.get_logger().warn(f"Frame capture error: {str(e)}")
                time.sleep(0.001)  # Brief pause on error

    def publish_static_transform(self):
        """Publish static transform from camera to LiDAR"""
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'body'  # FAST-LIO body frame (LiDAR frame)
        t.child_frame_id = 'camera_link'
        
        # Translation: 10cm forward, 10cm down
        t.transform.translation.x = 0.10
        t.transform.translation.y = 0.00
        t.transform.translation.z = -0.10
        
        # No rotation (aligned with LiDAR)
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = 0.0
        t.transform.rotation.w = 1.0
        
        self.tf_broadcaster.sendTransform(t)

    def odometry_callback(self, msg):
        """Store latest odometry data"""
        self.latest_odom = msg

    def transform_points_to_map(self, points):
        """Transform points from camera frame to map frame using odometry"""
        if len(points) == 0:
            return points
        
        # Get pose from odometry
        pos = self.latest_odom.pose.pose.position
        ori = self.latest_odom.pose.pose.orientation
        
        # Create transformation matrix from odometry (body to map)
        translation = np.array([pos.x, pos.y, pos.z])
        rotation = R.from_quat([ori.x, ori.y, ori.z, ori.w])
        body_to_map = np.eye(4)
        body_to_map[:3, :3] = rotation.as_matrix()
        body_to_map[:3, 3] = translation
        
        # Complete transformation: camera -> body -> map
        complete_transform = body_to_map @ self.realsense_to_lidar
        
        # Add homogeneous coordinates
        points_homo = np.hstack([points, np.ones((len(points), 1))])
        
        # Transform points
        transformed_homo = (complete_transform @ points_homo.T).T
        
        # Return XYZ coordinates
        return transformed_homo[:, :3]

    def create_pointcloud_msg(self, points, timestamp, frame_id):
        """Create PointCloud2 message from points array"""
        st_count = time.time()* 1000

        msg = PointCloud2() 
        msg.header.stamp = timestamp
        msg.header.frame_id = frame_id
        
        msg.height = 1
        msg.width = len(points)
        msg.is_dense = True
        msg.is_bigendian = False
        
        # Define fields
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)
        ]
        
        msg.point_step = 12  # 3 floats * 4 bytes
        msg.row_step = msg.point_step * msg.width
        # Pack point data
        
        # data = []
        # for point in points:
        #     data.extend(struct.pack('fff', float(point[0]), float(point[1]), float(point[2])))

        point_array = np.array(points, dtype= np.float32)
        data = point_array.tobytes()

        byte_length = point_array.nbytes  # or: len(data)
        self.data_buffer[:byte_length] = data
        msg.data = self.data_buffer[:byte_length]
        # self.data_buffer[:len(point_array)] = data
        # print(point_array.size,"point")
        # msg.data = (self.data_buffer[:len(point_array)])
        end_count = time.time() * 1000

        
        return msg

    def cleanup(self):
        """Cleanup RealSense resources"""
        self.running = False
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)
        
        if self.pipeline:
            try:
                self.pipeline.stop()
                self.get_logger().info("RealSense pipeline stopped")
            except Exception as e:
                self.get_logger().warn(f"Error stopping pipeline: {str(e)}")

    def __del__(self):
        """Destructor"""
        self.cleanup()


def main(args=None):
    rclpy.init(args=args)
    
    node = None
    try:
        node = RealSenseDirectTransformer()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        if node:
            node.get_logger().error(f"Node error: {str(e)}")
    finally:
        if node:
            node.cleanup()
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()