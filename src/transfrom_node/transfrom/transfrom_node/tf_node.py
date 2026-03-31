import rclpy
from rclpy.node import Node
import numpy as np
from scipy.spatial.transform import Rotation

from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformListener


class CoordTransformer(Node):
    def __init__(self):
        super().__init__('coord_transformer')

        # -------------------------------------------------------
        # 手眼校正結果 T_cam2end（相機 → 夾爪末端，固定不變）
        # -------------------------------------------------------
        t_cam2end = np.array([0.003808639660296986,
                              -0.041474081764147575,
                              -0.030755304268621598])

        R_cam2end = Rotation.from_quat([
            0.020649136652914984,   # qx
            0.01695785899498766,    # qy
            0.6950431233210157,     # qz
            0.718471364006919       # qw（scipy 順序是 xyzw）
        ]).as_matrix()

        self.T_cam2end = np.eye(4)
        self.T_cam2end[:3, :3] = R_cam2end
        self.T_cam2end[:3,  3] = t_cam2end

        # -------------------------------------------------------
        # TF：用來即時取得 T_end2base（夾爪末端 → 基座，隨手臂動更新）
        # -------------------------------------------------------
        self.tf_buffer   = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.base_frame = 'base_link'   # 手臂基座 frame
        self.end_frame  = 'link6'       # 手臂末端 frame

        # -------------------------------------------------------
        # Subscriber：接收 yolo_detector 的相機座標
        # 格式：[X0,Y0,Z0, X1,Y1,Z1, ...]，每 3 個一組
        # -------------------------------------------------------
        self.sub = self.create_subscription(
            Float32MultiArray,
            'object_3d_topic',
            self.callback,
            10
        )

        # -------------------------------------------------------
        # Publisher：發布轉換後的基座座標（格式相同）
        # -------------------------------------------------------
        self.pub = self.create_publisher(
            Float32MultiArray,
            'object_base_topic',
            10
        )

        self.get_logger().info('CoordTransformer node started.')

    # ---------------------------
    # 從 TF 取得 T_end2base（4x4）
    # ---------------------------
    def get_T_end2base(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.end_frame,
                rclpy.time.Time()
            )
        except Exception as e:
            self.get_logger().warn(f'TF 取得失敗: {e}')
            return None

        q = tf.transform.rotation
        t = tf.transform.translation

        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()

        T = np.eye(4)
        T[:3, :3] = R
        T[:3,  3] = [t.x, t.y, t.z]
        return T

    # ---------------------------
    # 主要轉換邏輯
    # ---------------------------
    def callback(self, msg: Float32MultiArray):
        data = msg.data

        # 資料長度必須是 3 的倍數
        if len(data) == 0 or len(data) % 3 != 0:
            self.get_logger().warn(f'收到的資料長度不合法: {len(data)}')
            return

        T_end2base = self.get_T_end2base()
        if T_end2base is None:
            return

        # 預先算好完整轉換矩陣（避免每個物體都重複乘）
        T_total = T_end2base @ self.T_cam2end

        output = []
        count = len(data) // 3

        for i in range(count):
            X_cam = data[i * 3]
            Y_cam = data[i * 3 + 1]
            Z_cam = data[i * 3 + 2]

            # 齊次座標
            P_cam = np.array([X_cam, Y_cam, Z_cam, 1.0])

            # 轉換至基座座標
            P_base = T_total @ P_cam

            output.extend([
                float(P_base[0]),
                float(P_base[1]),
                float(P_base[2]),
            ])

            self.get_logger().debug(
                f'物體 {i}: 相機({X_cam:.3f},{Y_cam:.3f},{Z_cam:.3f}) '
                f'→ 基座({P_base[0]:.3f},{P_base[1]:.3f},{P_base[2]:.3f})'
            )

        self.pub.publish(Float32MultiArray(data=output))


def main(args=None):
    rclpy.init(args=args)
    node = CoordTransformer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()