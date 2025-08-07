#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

import pyrealsense2 as rs
import cv2
import numpy as np

from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from cv_bridge import CvBridge
from std_msgs.msg import Header
import struct

from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped
import time

class RealSenseD405Publisher(Node):
    def __init__(self):
        super().__init__('realsense_d405_publisher')

        # Init RealSense
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 5)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 5)
        self.profile = self.pipeline.start(config)
        depth_sensor = self.profile.get_device().first_depth_sensor()
        # Align depth to color
        self.align = rs.align(rs.stream.color)

        # ROS setup
        self.bridge = CvBridge()
        self.timer = self.create_timer(1.0 / 15.0, self.timer_callback)

        self.depth_pub = self.create_publisher(Image, '/camera/depth/image_raw', 10)
        self.color_pub = self.create_publisher(Image, '/camera/color/image_raw', 10)
        self.caminfo_pub = self.create_publisher(CameraInfo, '/camera/color/camera_info', 10)
        self.pc_pub = self.create_publisher(PointCloud2, '/realsense/raw_pointcloud', 10)

        self.tf_broadcaster = TransformBroadcaster(self)

        self.frame_id = 'camera_link'# 0.0001
        self.depth_scale = depth_sensor.get_depth_scale()#0.001  # meters
        self.get_logger().info(f"Depth Scale is: {self.depth_scale}")


    def timer_callback(self):
        start =  time.time() * 1000
        frames = self.pipeline.wait_for_frames()
        frames = self.align.process(frames)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not depth_frame or not color_frame:
            return

        # Time
        now = self.get_clock().now().to_msg()

        # Convert images
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        # Publish color
        color_msg = self.bridge.cv2_to_imgmsg(color_image, encoding='bgr8')
        color_msg.header.stamp = now
        color_msg.header.frame_id = self.frame_id
        self.color_pub.publish(color_msg)

        # Publish depth
        depth_msg = self.bridge.cv2_to_imgmsg(depth_image, encoding='16UC1')
        depth_msg.header.stamp = now
        depth_msg.header.frame_id = self.frame_id
        self.depth_pub.publish(depth_msg)

        # Publish camera info
        intrin = color_frame.profile.as_video_stream_profile().intrinsics
        cam_info = CameraInfo()
        cam_info.header.stamp = now
        cam_info.header.frame_id = self.frame_id
        cam_info.width = intrin.width
        cam_info.height = intrin.height
        cam_info.k = [intrin.fx, 0, intrin.ppx,
                      0, intrin.fy, intrin.ppy,
                      0, 0, 1]
        cam_info.p = [intrin.fx, 0, intrin.ppx, 0,
                      0, intrin.fy, intrin.ppy, 0,
                      0, 0, 1, 0]
        cam_info.d = intrin.coeffs
        cam_info.distortion_model = 'plumb_bob'
        self.caminfo_pub.publish(cam_info)

        # Publish TF
        t = TransformStamped()
        t.header.stamp = now
        t.header.frame_id = 'base_link'
        t.child_frame_id = self.frame_id
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0
        t.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(t)

        # Publish PointCloud2
        pc_msg = self.pointcloud_from_depth(depth_image, intrin, now)
        end = time.time() * 1000

        print(end - start , 'test')
        self.pc_pub.publish(pc_msg)

    def pointcloud_from_depth(self, depth, intrin, stamp):
        points = []
        height, width = depth.shape
        
        for v in range(0, height, 2):
            for u in range(0, width, 2):
                d = depth[v, u]
                if d == 0:
                    continue
                z = d * self.depth_scale 
                x = (u - intrin.ppx) / intrin.fx * z
                y = (v - intrin.ppy) / intrin.fy * z
                points.append((x, y, z))

        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)
        ]
        header = Header()
        header.stamp = stamp
        header.frame_id = self.frame_id
        data = b''.join([struct.pack('fff', *p) for p in points])
        pc = PointCloud2()
        pc.header = header
        pc.height = 1
        pc.width = len(points)
        pc.fields = fields
        pc.is_bigendian = False
        pc.point_step = 12
        pc.row_step = 12 * len(points)
        pc.is_dense = True
        pc.data = data
        return pc


def main(args=None):
    rclpy.init(args=args)
    node = RealSenseD405Publisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pipeline.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
