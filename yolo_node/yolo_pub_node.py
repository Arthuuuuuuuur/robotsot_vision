import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from std_msgs.msg import String
from ultralytics import YOLO

class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        
        self.publisher_ = self.create_publisher(String, 'yolo_topic', 10)
        self.image_publisher_ = self.create_publisher(Image, 'yolo_image_topic', 10)

        # 設定訂閱者，接收來自 'camera_node' 的影像
        self.subscription = self.create_subscription(
            Image, 
            'camera_node', 
            self.image_callback, 
            10
        )
        
        self.bridge = CvBridge() 

        # 載入 YOLO 模型（請確保 yolov8n.pt 在同一目錄下或提供正確路徑）
        self.model = YOLO('yolov8n.pt')

        self.get_logger().info('YOLO Detector Node 已啟動')

    def image_callback(self, msg):
        cv_img= self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        cv_img = cv2.convertScaleAbs(cv_img, alpha=1.0, beta=0)  # 確保影像為 uint8 格式
        results = self.model(cv_img, conf=0.5)  # 設定信心度閾值為 0.5