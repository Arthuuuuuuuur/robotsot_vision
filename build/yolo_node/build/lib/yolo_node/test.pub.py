import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool

class FakeStartPublisher(Node):
    def __init__(self):
        super().__init__('fake_start_publisher')

        # 建立 publisher 發送到 start_detection topic
        self.publisher_start = self.create_publisher(Bool, 'start_detection', 10)

        # 設定只發一次
        self.sent = False

        # 每 0.5 秒檢查一次是否要發送
        self.timer = self.create_timer(0.5, self.send_start_signal)

    def send_start_signal(self):
        if not self.sent:
            msg = Bool()
            msg.data = True  # True = 開始偵測
            self.publisher_start.publish(msg)
            self.get_logger().info('已發送假開始訊號 (start_detection=True)')
            self.sent = True
        else:
            # 發送完成後可以停止 node 或什麼都不做
            pass

def main():
    rclpy.init()
    node = FakeStartPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()