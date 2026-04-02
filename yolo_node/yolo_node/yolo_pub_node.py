import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import os

from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from std_msgs.msg import Float32MultiArray, Int32MultiArray
from message_filters import ApproximateTimeSynchronizer, Subscriber
from ultralytics import YOLO
from rclpy.qos import qos_profile_sensor_data

class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')

        # 相機內參 (對應 1920x1080)
        self.fx = 1314.8191
        self.fy = 1312.7450
        self.cx = 978.7547
        self.cy = 556.5297

        # YOLO 模型載入
        package_share_directory = get_package_share_directory('yolo_node')
        model_path = os.path.join(package_share_directory, 'weights', 'best.pt')
        self.model = YOLO(model_path)

        self.bridge = CvBridge()

        # 設定 Subscriber (使用 QoS 以確保 1080p 穩定傳輸)
        self.rgb_sub = Subscriber(
            self, Image, '/camera/camera/color/image_raw', 
            qos_profile=qos_profile_sensor_data
        )
        self.depth_sub = Subscriber(
            self, Image, '/camera/camera/aligned_depth_to_color/image_raw',
            qos_profile=qos_profile_sensor_data
        )

        # 時間同步器 (1080p 處理較慢，slop 建議維持 0.1)
        self.sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=10,
            slop=3.0,
        )
        self.sync.registerCallback(self.sync_callback)

        # Publishers
        self.publisher_3d   = self.create_publisher(Float32MultiArray, 'object_3d_topic', 10)
        self.publisher_obj  = self.create_publisher(Int32MultiArray,   'yolo_objects',    10)

        self.get_logger().info('YoloDetector started at 1080p (Unit: CM)')

    def sync_callback(self, rgb_msg: Image, depth_msg: Image):
        # 1. 影像轉換
        frame       = self.bridge.imgmsg_to_cv2(rgb_msg,   'bgr8')
        depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')

        # 2. YOLO 推論 (1080p 建議仍維持 imgsz=640 內部縮放以確保 FPS，或改 1080)
        results = self.model(frame, conf=0.4, verbose=False, imgsz=640)
        boxes   = results[0].boxes
        annotated = results[0].plot()

        valid_obj_ids = []
        output_data   = []

        if boxes is not None and len(boxes) > 0:
            xywh    = boxes.xywh.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)

            for i in range(len(cls_ids)):
                u, v, w, h = xywh[i]
                u, v = int(u), int(v)
                obj_id = int(cls_ids[i])

                if obj_id not in [0, 5, 8, 17]:
                 continue


                # 取得 ROI 深度範圍
                x1 = max(int(u - w // 2), 0)
                x2 = min(int(u + w // 2), depth_image.shape[1])
                y1 = max(int(v - h // 2), 0)
                y2 = min(int(v + h // 2), depth_image.shape[0])

                cx_roi, cy_roi = (x1 + x2) // 2, (y1 + y2) // 2
                margin_x, margin_y = max(1, (x2 - x1) // 4), max(1, (y2 - y1) // 4)

                depth_roi = depth_image[
                    cy_roi - margin_y : cy_roi + margin_y,
                    cx_roi - margin_x : cx_roi + margin_x,
                ]
                depth_valid = depth_roi[depth_roi > 0]

                if len(depth_valid) == 0:
                    continue

                # --- 單位換算：mm 轉 cm ---
                Z = float(np.median(depth_valid)) / 1000.0  # 深度 (m)
                X = (u - self.cx) * Z / self.fx           # 水平 (m)
                Y = (v - self.cy) * Z / self.fy           # 垂直 (m)

                valid_obj_ids.append(obj_id)
                output_data.extend([X, Y, Z])

                # 標註畫面
                label = f'ID:{obj_id} X:{X:.1f} Y:{Y:.1f} Z:{Z:.1f}cm'
                cv2.putText(annotated, label, (u, v - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 3. 發布結果
        self.publisher_obj.publish(Int32MultiArray(data=[len(valid_obj_ids)] + valid_obj_ids))
        self.publisher_3d.publish(Float32MultiArray(data=output_data))

        # 4. 顯示 Debug 視窗 (1080p 畫面很大，建議縮放顯示)
        display_frame = cv2.resize(annotated, (960, 540))
        cv2.imshow("YOLO Detection (1080p to 540p View)", display_frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()