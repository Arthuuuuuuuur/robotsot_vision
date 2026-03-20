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

        self.subscription = self.create_subscription(Image, 'camera_node', self.image_callback, 10)
        
        self.bridge = CvBridge()

    # hev設定
    # ＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝===============

    # 綠色
    green_lower = np.array([35, 52, 72], np.uint8) 
    green_upper = np.array([102, 255, 255], np.uint8)
    
    # 藍色
    blue_lower = np.array([94, 80, 2], np.uint8)
    blue_upper = np.array([120, 255, 255], np.uint8)

    # 黃色
    yellow_lower = np.array([15, 100, 100], np.uint8)
    yellow_upper = np.array([30, 255, 255], np.uint8)

    # ＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝＝================


    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        color= {
            "green": (self.green_lower, self.green_upper,),
            "blue": (self.blue_lower, self.blue_upper),
            "yellow": (self.yellow_lower, self.yellow_upper)
        }
        detector_list= []
        detected_objects = []  # 存 (color_name, x)


        for color_name, (lower, upper) in color.items():
            mask = cv2.inRange(hsv, lower, upper)
            mask = cv2.dilate(mask, np.ones((5, 5), "uint8"))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if cv2.contourArea(cnt) > 500:
                    x, y, w, h = cv2.boundingRect(cnt)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, color_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
                    detected_objects.append((color_name, x))

        detected_objects.sort(key=lambda x: x[1])  # 按 x 坐標排序
        detector_list = [obj[0] for obj in detected_objects]

        if detector_list:
            print("detected colors: ", detector_list)
            msg=String()
            msg.data = ', '.join(detector_list)
            self.publisher_.publish(msg)
            self.get_logger().info('Publishing: "%s"' % msg.data)
        cv2.imshow("Color Detection", frame)
        cv2.waitKey(1)
        

def main(args=None):
    rclpy.init(args=args)
    node = ColorDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Node stopping...')
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()