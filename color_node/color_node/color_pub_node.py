import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from std_msgs.msg import String

class ColorDetector(Node):
    def __init__(self):
        super().__init__('color_detector')
        
        self.publisher_ = self.create_publisher(String, 'color_topic', 10)

        
        self.subscription = self.create_subscription(
            Image, 
            '/camera/camera/color/image_raw', 
            self.image_callback, 
            10
        )
        
        self.bridge = CvBridge() # 用於 ROS2 影像與 OpenCV 格式轉換

        # HSV 
        self.green_lower = np.array([40, 100, 100], np.uint8) 
        self.green_upper = np.array([90, 255, 255], np.uint8)
        
        # 藍色
        self.blue_lower = np.array([100, 150, 80], np.uint8) 
        self.blue_upper = np.array([124, 255, 255], np.uint8)

        # 黃色
        self.yellow_lower = np.array([15, 100, 100], np.uint8)
        self.yellow_upper = np.array([30, 255, 255], np.uint8)

        self.get_logger().info('Color Detector Node 已啟動')

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        color_map = {
            "green": (self.green_lower, self.green_upper),
            "blue": (self.blue_lower, self.blue_upper),
            "yellow": (self.yellow_lower, self.yellow_upper)
        }
        
        detected_objects = []

        for color_name, (lower, upper) in color_map.items():
            mask = cv2.inRange(hsv, lower, upper)
            
            # --- 強化過濾開始 ---
            kernel = np.ones((5, 5), np.uint8)
            # 1. 開運算：先侵蝕後膨脹，可以消除細長電線與毛邊
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            # 2. 膨脹：強化剩下的方塊特徵
            mask = cv2.dilate(mask, kernel, iterations=1)
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 3500: # 稍微提高面積門檻，過濾滑鼠局部
                    x, y, w, h = cv2.boundingRect(cnt)
                    
                    # 3. 長寬比檢查：FIRA 方塊是長方形，長寬比通常在 0.5 ~ 2.0 之間
                    # 黑色滑鼠或雜訊通常形狀不規則
                    aspect_ratio = float(w) / h
                    if 0.4 < aspect_ratio < 2.5: 
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(frame, color_name, (x, y - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
                        detected_objects.append((color_name, x))
        if detected_objects:
            res_msg = String()
            res_msg.data = ', '.join([obj[0] for obj in detected_objects])
            self.publisher_.publish(res_msg)
            self.get_logger().info('發布辨識結果: "%s"' % res_msg.data)

        # 6. 顯示即時畫面
        cv2.imshow("Color Detection Result", frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = ColorDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # 結束時關閉視窗並釋放資源
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()