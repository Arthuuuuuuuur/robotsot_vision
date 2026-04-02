import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import os

from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from std_msgs.msg import Float32MultiArray, Int32MultiArray, Bool
from message_filters import ApproximateTimeSynchronizer, Subscriber
from ultralytics import YOLO
from rclpy.qos import qos_profile_sensor_data

# 目標 ID 對應表
TARGET_IDS = {0: 'A', 5: 'F', 19: 'T', 17: 'R'}
# 夾取順序 F→T→R→A
PICKUP_ORDER = [5, 19, 17, 0]
# 穩定判斷參數
STABLE_FRAMES    = 5      # 連續幾幀
STABLE_THRESHOLD = 0.01   # 座標變化範圍 (m)，1cm


class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')

        # 相機內參
        self.fx = 1314.8191
        self.fy = 1312.7450
        self.cx = 978.7547
        self.cy = 556.5297

        # YOLO 模型載入
        package_share_directory = get_package_share_directory('yolo_node')
        model_path = os.path.join(package_share_directory, 'weights', 'best.pt')
        self.model = YOLO(model_path)

        self.bridge = CvBridge()

        # 狀態控制
        self.detecting      = False   # 是否正在偵測
        self.task_published = False   # 是否已發布任務清單

        # 每個 ID 的座標歷史（最近 STABLE_FRAMES 幀）
        self.coord_history  = {obj_id: [] for obj_id in TARGET_IDS}

        # 已鎖定的目標 {id: (X, Y, Z)}
        self.locked_targets = {}

        # Subscribers
        self.rgb_sub = Subscriber(
            self, Image, '/camera/camera/color/image_raw',
            qos_profile=qos_profile_sensor_data
        )
        self.depth_sub = Subscriber(
            self, Image, '/camera/camera/aligned_depth_to_color/image_raw',
            qos_profile=qos_profile_sensor_data
        )
        self.sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=10,
            slop=0.1,
        )
        self.sync.registerCallback(self.sync_callback)

        # 接收主控的開始信號
        self.create_subscription(Bool, 'start_detection', self.start_callback, 10)

        # # Publishers
        self.publisher_3d   = self.create_publisher(Float32MultiArray, 'object_3d_topic', 10)
        self.publisher_obj  = self.create_publisher(Int32MultiArray,   'yolo_objects',    10)
        self.publisher_task = self.create_publisher(Float32MultiArray, 'task_topic',       10)

        # 偵測完成通知主控
        self.publisher_done = self.create_publisher(Bool, 'detection_done', 10)

        self.get_logger().info('YoloDetector 已啟動，等待 start_detection 信號...')

    # --------------------------------------------------
    # 接收開始信號
    # --------------------------------------------------
    def start_callback(self, msg: Bool):
        if msg.data and not self.task_published:
            # 重置所有狀態，允許重複使用
            self.detecting      = True
            self.task_published = False
            self.locked_targets = {}
            self.coord_history  = {obj_id: [] for obj_id in TARGET_IDS}
            self.get_logger().info('收到開始信號，開始偵測...')
        elif not msg.data:
            self.detecting = False
            self.get_logger().info('收到停止信號，暫停偵測。')

    # --------------------------------------------------
    # 穩定判斷
    # --------------------------------------------------
    def is_stable(self, coords):
        if len(coords) < STABLE_FRAMES:
            return False
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        zs = [c[2] for c in coords]
        return (np.std(xs) < STABLE_THRESHOLD and
                np.std(ys) < STABLE_THRESHOLD and
                np.std(zs) < STABLE_THRESHOLD)

    # --------------------------------------------------
    # 主要 callback
    # --------------------------------------------------
    def sync_callback(self, rgb_msg: Image, depth_msg: Image):

        frame       = self.bridge.imgmsg_to_cv2(rgb_msg,   'bgr8')
        depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        annotated   = frame.copy()

        # 尚未收到開始信號或已完成，只顯示畫面不處理
        if not self.detecting or self.task_published:
            status_text = '等待開始...' if not self.detecting else '偵測完成'
            cv2.putText(annotated, status_text, (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3)
            display_frame = cv2.resize(annotated, (960, 540))
            cv2.imshow('YOLO Detection', display_frame)
            cv2.waitKey(1)
            return

        results   = self.model(frame, conf=0.4, verbose=False, imgsz=640)
        boxes     = results[0].boxes
        annotated = results[0].plot()

        valid_obj_ids = []
        output_data   = []

        if boxes is not None and len(boxes) > 0:
            xywh    = boxes.xywh.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)

            for i in range(len(cls_ids)):
                u, v, w, h = xywh[i]
                u, v   = int(u), int(v)
                obj_id = int(cls_ids[i])

                # 只處理 F, T, R, A
                if obj_id not in TARGET_IDS:
                    continue

                # 深度計算
                x1 = max(int(u - w // 2), 0)#左邊匡
                x2 = min(int(u + w // 2), depth_image.shape[1])#右邊匡
                y1 = max(int(v - h // 2), 0)#上邊匡
                y2 = min(int(v + h // 2), depth_image.shape[0])#下邊匡

                cx_roi   = (x1 + x2) // 2
                cy_roi   = (y1 + y2) // 2
                margin_x = max(1, (x2 - x1) // 4)
                margin_y = max(1, (y2 - y1) // 4)

                depth_roi   = depth_image[
                    cy_roi - margin_y : cy_roi + margin_y,
                    cx_roi - margin_x : cx_roi + margin_x,
                ]
                depth_valid = depth_roi[depth_roi > 0]

                if len(depth_valid) == 0:
                    continue

                # 單位：mm → m
                Z = float(np.median(depth_valid)) / 1000.0
                X = (u - self.cx) * Z / self.fx
                Y = (v - self.cy) * Z / self.fy

                valid_obj_ids.append(obj_id)
                output_data.extend([X, Y, Z])

                # 更新座標歷史
                history = self.coord_history[obj_id]
                history.append((X, Y, Z))
                if len(history) > STABLE_FRAMES:
                    history.pop(0)

                # 判斷是否穩定並鎖定
                if obj_id not in self.locked_targets and self.is_stable(history):
                    avg_x = sum(c[0] for c in history) / STABLE_FRAMES
                    avg_y = sum(c[1] for c in history) / STABLE_FRAMES
                    avg_z = sum(c[2] for c in history) / STABLE_FRAMES
                    self.locked_targets[obj_id] = (avg_x, avg_y, avg_z)
                    self.get_logger().info(
                        f'鎖定 {TARGET_IDS[obj_id]}: '
                        f'X={avg_x:.3f} Y={avg_y:.3f} Z={avg_z:.3f} m'
                    )

                # 標註畫面
                status = '(鎖定)' if obj_id in self.locked_targets else f'({len(self.coord_history[obj_id])}/{STABLE_FRAMES}幀)'
                label  = f'{TARGET_IDS[obj_id]}{status} X:{X:.2f} Y:{Y:.2f} Z:{Z:.2f}m'
                cv2.putText(annotated, label, (u, v - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        # 每幀即時發布（供監看用）
        self.publisher_obj.publish(Int32MultiArray(data=[len(valid_obj_ids)] + valid_obj_ids))
        self.publisher_3d.publish(Float32MultiArray(data=output_data))

        # 所有出現過的 ID 都鎖定才發布任務
        detected_ids = [oid for oid, h in self.coord_history.items() if len(h) > 0]
        if len(detected_ids) > 0 and all(oid in self.locked_targets for oid in detected_ids):
            self._publish_task()

        # Debug 視窗
        display_frame = cv2.resize(annotated, (960, 540))
        cv2.imshow('YOLO Detection', display_frame)
        cv2.waitKey(1)

    # --------------------------------------------------
    # 發布任務清單（只發一次）並通知主控完成
    # --------------------------------------------------
    def _publish_task(self):
        task_data = []
        count = 0
        for obj_id in PICKUP_ORDER:
            if obj_id in self.locked_targets:
                X, Y, Z = self.locked_targets[obj_id]
                task_data.extend([float(obj_id), X, Y, Z])
                count += 1

        # 格式：[count, id0, X0, Y0, Z0,  id1, X1, Y1, Z1, ...]
        final_data = [float(count)] + task_data
        self.publisher_task.publish(Float32MultiArray(data=final_data))

        # 通知主控偵測完成
        self.publisher_done.publish(Bool(data=True))

        self.task_published = True
        self.detecting      = False

        self.get_logger().info('=== 任務清單已發布，通知主控完成 ===')
        for obj_id in PICKUP_ORDER:
            if obj_id in self.locked_targets:
                X, Y, Z = self.locked_targets[obj_id]
                self.get_logger().info(
                    f'  {TARGET_IDS[obj_id]}: X={X:.3f} Y={Y:.3f} Z={Z:.3f} m'
                )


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