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
            'camera_node', 
            self.image_callback, 
            10
        )
        
        self.bridge = CvBridge() # 用於 ROS2 影像與 OpenCV 格式轉換

        # HSV 
        # 綠色
        self.green_lower = np.array([35, 52, 72], np.uint8) 
        self.green_upper = np.array([102, 255, 255], np.uint8)
        
        # 藍色
        self.blue_lower = np.array([94, 80, 2], np.uint8)
        self.blue_upper = np.array([120, 255, 255], np.uint8)

        # 黃色
        self.yellow_lower = np.array([15, 100, 100], np.uint8)
        self.yellow_upper = np.array([30, 255, 255], np.uint8)

        self.get_logger().info('Color Detector Node 已啟動')

    def image_callback(self, msg):
        # 1. 將 ROS2 影像轉成 OpenCV 
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        
        # 2. 將 BGR轉為HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
    
        color_map = {
            "green": (self.green_lower, self.green_upper),
            "blue": (self.blue_lower, self.blue_upper),
            "yellow": (self.yellow_lower, self.yellow_upper)
        }
        
        detected_objects = []  # 用來存儲偵測到的 (顏色名稱, x 座標)


        for color_name, (lower, upper) in color_map.items():
            # 建立遮罩：符合範圍的變白色，其餘黑色
            mask = cv2.inRange(hsv, lower, upper)
            # 膨脹處理：填補白色區塊的小洞
            mask = cv2.dilate(mask, np.ones((5, 5), "uint8"))
            
            # 尋找輪廓
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours:
                if cv2.contourArea(cnt) > 1000:
                    x, y, w, h = cv2.boundingRect(cnt)
                    # 在原圖畫上綠色框框與顏色標籤
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, color_name, (x, y - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
                    
                    # 儲存顏色與 x 座標，之後用來排序
                    detected_objects.append((color_name, x))

        # 4. 按 x 座標由小到大排序（實現由左至右辨識）
        detected_objects.sort(key=lambda x: x[1])
        detector_list = [obj[0] for obj in detected_objects]

        # 5. 如果有偵測到物體，則發布字串訊息
        if detector_list:
            res_msg = String()
            res_msg.data = ', '.join(detector_list)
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