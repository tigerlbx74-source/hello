import time
from collections import deque

import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Twist
import numpy as nps


class Go2OccupancyMap2DClustering(Node):
    def __init__(self):
        super().__init__('go2_occupancy_map_2d_clustering')

        # ==============================
        # 기본 설정
        # ==============================
        self.declare_parameter('map_topic', '/occupancy_map')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')

        self.declare_parameter('front_min_dist', 0.15)
        self.declare_parameter('front_max_dist', 1.5)
        self.declare_parameter('side_half_width', 0.8)

        self.declare_parameter('forward_speed', 0.20)
        self.declare_parameter('turn_speed', 0.40)
        self.declare_parameter('avoid_duration', 1.2)

        self.declare_parameter('unknown_is_obstacle', False)
        self.declare_parameter('front_is_minus_x', True)

        # 클러스터링 조건
        self.declare_parameter('min_cluster_size', 8)
        self.declare_parameter('danger_distance', 1.0)

        map_topic = self.get_parameter('map_topic').value
        cmd_vel_topic = self.get_parameter('cmd_vel_topic').value

        self.front_min_dist = self.get_parameter('front_min_dist').value
        self.front_max_dist = self.get_parameter('front_max_dist').value
        self.side_half_width = self.get_parameter('side_half_width').value

        self.forward_speed = self.get_parameter('forward_speed').value
        self.turn_speed = self.get_parameter('turn_speed').value
        self.avoid_duration = self.get_parameter('avoid_duration').value

        self.unknown_is_obstacle = self.get_parameter('unknown_is_obstacle').value
        self.front_is_minus_x = self.get_parameter('front_is_minus_x').value

        self.min_cluster_size = self.get_parameter('min_cluster_size').value
        self.danger_distance = self.get_parameter('danger_distance').value

        self.map_sub = self.create_subscription(
            OccupancyGrid,
            map_topic,
            self.map_callback,
            10
        )

        self.cmd_pub = self.create_publisher(
            Twist,
            cmd_vel_topic,
            10
        )

        self.current_twist = Twist()
        self.current_state = "INIT"
        self.avoidance_end_time = 0.0
        self.last_map_time = time.time()

        self.timer = self.create_timer(0.1, self.timer_callback)

        self.get_logger().info("Go2 2D Clustering 장애물 회피 노드 시작")

    def clamp(self, value, min_value, max_value):
        return max(min_value, min(value, max_value))

    def is_obstacle_cell(self, value):
        if self.unknown_is_obstacle:
            return value == 100 or value == -1
        return value == 100

    def connected_component_clustering(self, obstacle_mask):
        """
        2D Occupancy Grid에서 연결된 장애물 셀들을 클러스터로 묶음
        obstacle_mask: True = 장애물, False = 빈 공간
        """
        height, width = obstacle_mask.shape
        visited = np.zeros_like(obstacle_mask, dtype=bool)

        clusters = []

        directions = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]

        for y in range(height):
            for x in range(width):
                if not obstacle_mask[y, x] or visited[y, x]:
                    continue

                queue = deque()
                queue.append((y, x))
                visited[y, x] = True

                cluster_cells = []

                while queue:
                    cy, cx = queue.popleft()
                    cluster_cells.append((cy, cx))

                    for dy, dx in directions:
                        ny = cy + dy
                        nx = cx + dx

                        if ny < 0 or ny >= height or nx < 0 or nx >= width:
                            continue

                        if obstacle_mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            queue.append((ny, nx))

                if len(cluster_cells) >= self.min_cluster_size:
                    clusters.append(cluster_cells)

        return clusters

    def map_callback(self, msg):
        self.last_map_time = time.time()

        res = msg.info.resolution
        width = msg.info.width
        height = msg.info.height

        grid = np.array(msg.data).reshape((height, width))

        center_x = width // 2
        center_y = height // 2

        x_start = int(self.front_min_dist / res)
        x_end = int(self.front_max_dist / res)
        y_side = int(self.side_half_width / res)

        y_min = self.clamp(center_y - y_side, 0, height)
        y_max = self.clamp(center_y + y_side, 0, height)

        if self.front_is_minus_x:
            x_min = self.clamp(center_x - x_end, 0, width)
            x_max = self.clamp(center_x - x_start, 0, width)
        else:
            x_min = self.clamp(center_x + x_start, 0, width)
            x_max = self.clamp(center_x + x_end, 0, width)

        roi = grid[y_min:y_max, x_min:x_max]

        obstacle_mask = np.zeros_like(roi, dtype=bool)

        if self.unknown_is_obstacle:
            obstacle_mask[(roi == 100) | (roi == -1)] = True
        else:
            obstacle_mask[roi == 100] = True

        clusters = self.connected_component_clustering(obstacle_mask)

        current_time = time.time()

        if current_time < self.avoidance_end_time:
            self.current_state = "FORCED_AVOID"
            return

        if len(clusters) == 0:
            self.current_state = "FORWARD"
            self.current_twist.linear.x = self.forward_speed
            self.current_twist.angular.z = 0.0
            return

        danger_clusters = []

        for cluster in clusters:
            cells = np.array(cluster)

            local_y_mean = np.mean(cells[:, 0])
            local_x_mean = np.mean(cells[:, 1])

            global_y = y_min + local_y_mean
            global_x = x_min + local_x_mean

            dx_cell = global_x - center_x
            dy_cell = global_y - center_y

            dx_m = dx_cell * res
            dy_m = dy_cell * res

            distance = np.sqrt(dx_m ** 2 + dy_m ** 2)

            if distance <= self.danger_distance:
                danger_clusters.append({
                    "size": len(cluster),
                    "x_m": dx_m,
                    "y_m": dy_m,
                    "distance": distance
                })

        if len(danger_clusters) == 0:
            self.current_state = "FORWARD"
            self.current_twist.linear.x = self.forward_speed
            self.current_twist.angular.z = 0.0
            return

        nearest = min(danger_clusters, key=lambda c: c["distance"])

        self.get_logger().warning(
            f"위험 클러스터 감지: "
            f"size={nearest['size']}, "
            f"x={nearest['x_m']:.2f}m, "
            f"y={nearest['y_m']:.2f}m, "
            f"dist={nearest['distance']:.2f}m"
        )

        self.avoidance_end_time = current_time + self.avoid_duration

        self.current_twist.linear.x = 0.0

        # y가 양수면 왼쪽 장애물 → 오른쪽 회전
        # y가 음수면 오른쪽 장애물 → 왼쪽 회전
        if nearest["y_m"] > 0:
            self.current_twist.angular.z = -self.turn_speed
        else:
            self.current_twist.angular.z = self.turn_speed

        self.current_state = "AVOIDING"

    def timer_callback(self):
        if time.time() - self.last_map_tisme > 1.0:
            if self.current_state != "MAP_TIMEOUT":
                self.get_logger().warning("Occupancy Map 수신 끊김. 로봇 정지")
                self.current_state = "MAP_TIMEOUT"

            self.stop_robot()
            return

        self.cmd_pub.publish(self.current_twist)

    def stop_robot(self):
        stop_msg = Twist()
        self.cmd_pub.publish(stop_msg)


def main(args=None):
    rclpy.init(args=args)
    node = Go2OccupancyMap2DClustering()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info("Ctrl+C 입력. 로봇 정지")

    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()