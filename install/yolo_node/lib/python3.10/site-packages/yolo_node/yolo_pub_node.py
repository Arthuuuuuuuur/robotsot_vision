import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import os  # 新增
from ament_index_python.packages import get_package_share_directory  # 新增
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from std_msgs.msg import Int32MultiArray
from ultralytics import YOLO

class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        
        # --- 路徑設定開始 ---
        # 取得 yolo_node 套件在安裝後的路徑
        package_share_directory = get_package_share_directory('yolo_node')
        # 指向我們在 setup.py 設定搬運過去的 weights 資料夾
        model_path = os.path.join(package_share_directory, 'weights', 'best.pt')
        
        self.get_logger().info(f'正在載入模型路徑: {model_path}')
        # 載入 YOLO 模型
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            self.get_logger().error(f'模型載入失敗，請檢查檔案是否存在: {e}')
        # --- 路徑設定結束 ---

        self.id_publisher_ = self.create_publisher(Int32MultiArray, 'yolo_topic', 10)
        self.image_publisher_ = self.create_publisher(Image, 'yolo_image_topic', 10)

        # 接收來自相機節點的影像
        self.subscription = self.create_subscription(
            Image, 
            'camera_node', 
            self.image_callback, 
            10
        )
        
        self.bridge = CvBridge() 
        self.get_logger().info('YOLO Detector Node 已啟動')

    def image_callback(self, msg):
        # 將 ROS Image 轉換為 OpenCV 格式
        cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        # 影像增強（你原本的設定）
        cv_img = cv2.convertScaleAbs(cv_img, alpha=1.2, beta=10)  

        # 執行推論
        results = self.model(cv_img, conf=0.5) 

        box = results[0].boxes
        detected_objects = Int32MultiArray()
        
        # 提取類別 ID
        if box is not None and len(box) > 0:
            detected_objects.data = box.cls.cpu().numpy().astype(int).tolist()
        
        # 發布偵測結果（類別 ID 陣列）
        self.id_publisher_.publish(detected_objects)

        # 繪製偵測結果並發布影像
        annotated_frame = results[0].plot()
        ros_image = self.bridge.cv2_to_imgmsg(annotated_frame, encoding="bgr8")
        self.image_publisher_.publish(ros_image)

def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("收到停止指令，關閉中...")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()