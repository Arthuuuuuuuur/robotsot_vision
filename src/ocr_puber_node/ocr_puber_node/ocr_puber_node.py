import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import os
import easyocr

from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from std_msgs.msg import Float32MultiArray, Bool
from message_filters import ApproximateTimeSynchronizer, Subscriber
from ultralytics import YOLO
from rclpy.qos import qos_profile_sensor_data

# YOLO 目標 ID（只用來確認是否偵測到木塊，分類由 OCR 決定）
TARGET_IDS = {0: 'A', 5: 'F', 19: 'T', 17: 'R'}

# OCR 字母對應表
LETTER_TO_ID = {'F': 5, 'I': 19, 'R': 17, 'A': 0}
ID_TO_LETTER = {5: 'F', 19: 'I', 17: 'R', 0: 'A'}
VALID_LETTERS = {'F', 'I', 'R', 'A'}
# I 容易被誤認的字元
I_ALIASES = {'1', 'L', 'l', '|', 'i'}

# 夾取順序 F→I→R→A
PICKUP_ORDER = [5, 19, 17, 0]

# 穩定判斷參數
STABLE_FRAMES    = 8
STABLE_THRESHOLD = 0.015  # 座標變化範圍 (m)

MODE_IDLE      = 'idle'
MODE_COLLECT   = 'collect'
MODE_PLACEMENT = 'placement'


class OcrPuberNode(Node):
    def __init__(self):
        super().__init__('ocr_puber_node')

        # 相機內參（預設值，會被 camera_info 覆蓋）
        self.fx = 1314.8191
        self.fy = 1312.7450
        self.cx = 978.7547
        self.cy = 556.5297
        self.camera_info_received = False

        # YOLO 模型載入
        package_share_directory = get_package_share_directory('ocr_puber_node')
        model_path = os.path.join(package_share_directory, 'weights', 'best.pt')
        self.model = YOLO(model_path)

        # EasyOCR 初始化
        self.get_logger().info('初始化 EasyOCR（第一次執行需下載模型）...')
        self.ocr_reader = easyocr.Reader(['en'], gpu=True)
        self.get_logger().info('EasyOCR 初始化完成。')

        self.bridge = CvBridge()
        cv2.namedWindow('OCR Detection', cv2.WINDOW_NORMAL)

        # 狀態控制
        self.mode           = MODE_IDLE
        self.task_published = False
        self.coord_history  = {obj_id: [] for obj_id in LETTER_TO_ID.values()}
        self.locked_targets = {}
        self.pending_result = None  # (mode, final_data)

        # 固定 0.5s 持續發布 timer
        self.create_timer(0.5, self._timer_publish_callback)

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
            slop=0.2,
        )
        self.sync.registerCallback(self.sync_callback)

        # 訂閱相機內參（動態取得真實內參，比寫死的準確）
        self.create_subscription(
            CameraInfo, '/camera/camera/color/camera_info',
            self.camera_info_callback, 10
        )

        # 接收主控的開始信號
        self.create_subscription(Bool, 'start_detection',           self.start_collect_callback,   10)
        self.create_subscription(Bool, 'start_placement_detection', self.start_placement_callback, 10)

        # Publishers
        self.publisher_task      = self.create_publisher(Float32MultiArray, 'task_topic',      10)
        self.publisher_done      = self.create_publisher(Bool,              'detection_done',   10)
        self.publisher_placement = self.create_publisher(Float32MultiArray, 'placement_topic',  10)
        self.publisher_pl_done   = self.create_publisher(Bool,              'placement_done',   10)

        self.get_logger().info('OcrPuberNode 已啟動，等待 camera_info 與 start_detection 信號...')

    # --------------------------------------------------
    # 相機內參 callback（只更新一次）
    # --------------------------------------------------
    def camera_info_callback(self, msg: CameraInfo):
        if self.camera_info_received:
            return
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
        self.camera_info_received = True
        self.get_logger().info(
            f'[CameraInfo] 取得相機內參: '
            f'fx={self.fx:.2f}, fy={self.fy:.2f}, '
            f'cx={self.cx:.2f}, cy={self.cy:.2f}'
        )

    # --------------------------------------------------
    # 重置偵測狀態
    # --------------------------------------------------
    def _reset_state(self):
        self.task_published = False
        self.locked_targets = {}
        self.coord_history  = {obj_id: [] for obj_id in LETTER_TO_ID.values()}

    # --------------------------------------------------
    # 接收開始信號
    # --------------------------------------------------
    def start_collect_callback(self, msg: Bool):
        if msg.data:
            self._reset_state()
            self.mode = MODE_COLLECT
            self.get_logger().info('收到開始信號，開始收集區偵測...')
        elif not msg.data:
            self.mode = MODE_IDLE
            self.get_logger().info('收到停止信號，暫停偵測。')

    def start_placement_callback(self, msg: Bool):
        if msg.data:
            self._reset_state()
            self.mode = MODE_PLACEMENT
            self.get_logger().info('收到開始信號，開始卸貨區偵測...')
        elif not msg.data:
            self.mode = MODE_IDLE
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
        if self.mode == MODE_IDLE or self.task_published:
            status_text = '等待開始...' if self.mode == MODE_IDLE else '偵測完成'
            cv2.putText(annotated, status_text, (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3)
            display_frame = cv2.resize(annotated, (960, 540))
            cv2.imshow('OCR Detection', display_frame)
            cv2.waitKey(1)
            return

        # 如果還沒收到 camera_info，log 警告（每 5 秒一次）
        if not self.camera_info_received:
            self.get_logger().warn(
                '尚未收到 camera_info，使用預設內參（可能不準確）',
                throttle_duration_sec=5.0
            )

        results   = self.model(frame, conf=0.2, verbose=False, imgsz=1280)
        boxes     = results[0].boxes
        annotated = results[0].plot()

        if boxes is not None and len(boxes) > 0:
            xywh    = boxes.xywh.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)

            for i in range(len(cls_ids)):
                u, v, w, h  = xywh[i]
                u, v        = int(u), int(v)
                yolo_cls_id = int(cls_ids[i])

                # YOLO 只確認是否偵測到木塊類別
                if yolo_cls_id not in TARGET_IDS:
                    continue

                # bounding box 座標
                x1 = max(int(u - w // 2), 0)
                x2 = min(int(u + w // 2), frame.shape[1])
                y1 = max(int(v - h // 2), 0)
                y2 = min(int(v + h // 2), frame.shape[0])

                # 裁出 ROI，放大後送 OCR
                roi = frame[y1:y2, x1:x2]
                if roi.size == 0:
                    continue

                roi = cv2.resize(roi, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

                ocr_results = self.ocr_reader.readtext(
                    roi, detail=0, allowlist='FIRA'
                )

                if len(ocr_results) == 0:
                    continue

                letter = ocr_results[0].strip().upper()
                if letter not in VALID_LETTERS:
                    continue

                obj_id = LETTER_TO_ID[letter]

                # 深度計算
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
                        f'鎖定 {letter}(OCR): '
                        f'X={avg_x:.3f} Y={avg_y:.3f} Z={avg_z:.3f} m'
                    )

                # 標註畫面
                mode_tag = '[collect]' if self.mode == MODE_COLLECT else '[placement]'
                status   = '(鎖定)' if obj_id in self.locked_targets else f'({len(self.coord_history[obj_id])}/{STABLE_FRAMES}幀)'
                label    = f'{mode_tag}{letter}{status} X:{X:.2f} Y:{Y:.2f} Z:{Z:.2f}m'
                cv2.putText(annotated, label, (u, v - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        # 所有出現過的 ID 都鎖定才發布任務
        detected_ids = [oid for oid, h in self.coord_history.items() if len(h) > 0]
        if len(detected_ids) > 0 and all(oid in self.locked_targets for oid in detected_ids):
            self._publish_result()

        # Debug 視窗
        display_frame = cv2.resize(annotated, (960, 540))
        cv2.namedWindow('OCR Detection', cv2.WINDOW_NORMAL)
        cv2.imshow('OCR Detection', display_frame)
        cv2.waitKey(1)

    # --------------------------------------------------
    # 0.5s timer：持續發布最終結果
    # --------------------------------------------------
    def _timer_publish_callback(self):
        if self.pending_result is None:
            return
        mode, final_data = self.pending_result
        if mode == MODE_COLLECT:
            self.publisher_task.publish(Float32MultiArray(data=final_data))
        elif mode == MODE_PLACEMENT:
            self.publisher_placement.publish(Float32MultiArray(data=final_data))

    # --------------------------------------------------
    # 鎖定完成：儲存結果、通知主控（done 只發一次）
    # --------------------------------------------------
    def _publish_result(self):
        task_data = []
        count = 0
        for obj_id in PICKUP_ORDER:
            if obj_id in self.locked_targets:
                X, Y, Z = self.locked_targets[obj_id]
                task_data.extend([float(obj_id), X, Y, Z])
                count += 1

        # 格式：[count, id0, X0, Y0, Z0,  id1, X1, Y1, Z1, ...]
        final_data = [float(count)] + task_data
        self.pending_result = (self.mode, final_data)

        if self.mode == MODE_COLLECT:
            self.publisher_task.publish(Float32MultiArray(data=final_data))
            self.publisher_done.publish(Bool(data=True))
            self.get_logger().info('=== 收集區任務清單已發布，通知主控完成 ===')
        elif self.mode == MODE_PLACEMENT:
            self.publisher_placement.publish(Float32MultiArray(data=final_data))
            self.publisher_pl_done.publish(Bool(data=True))
            self.get_logger().info('=== 卸貨區偵測結果已發布，通知主控完成 ===')

        self.task_published = True
        self.mode           = MODE_IDLE

        for obj_id in PICKUP_ORDER:
            if obj_id in self.locked_targets:
                X, Y, Z = self.locked_targets[obj_id]
                self.get_logger().info(
                    f'  {ID_TO_LETTER[obj_id]}: X={X:.3f} Y={Y:.3f} Z={Z:.3f} m'
                )


def main(args=None):
    rclpy.init(args=args)
    node = OcrPuberNode()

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