# crazyflie_controller.py
from rl_agent import DQNAgent
import time
import numpy as np

# 기존에 있던
# - 센서 로깅
# - 안전 레이어
# - battery 보호
# - commander.send_hover_setpoint
# 코드는 거의 그대로 유지

def main():
    agent = DQNAgent(
        use_onnx=True,
        model_path="model.onnx"
    )

    # Crazyflie 연결 코드
    # logger 설정
    # takeoff

    prev_cmd = np.zeros(3)
    t0 = time.time()

    while time.time() - t0 < 45:
        now = time.time()

        # ranges 읽기
        ranges = get_latest_ranges()

        # 안전 레이어
        handled, hard_cmd = safety_check(ranges)

        if handled:
            vx, vy, yaw = hard_cmd
        else:
            mode = agent.step(ranges, now)

            if mode == 'FWD':
                vx, vy, yaw = 0.14, 0.0, 0.0
            elif mode == 'TURN_L':
                vx, vy, yaw = 0.0, 0.0, +120
            else:
                vx, vy, yaw = 0.0, 0.0, -120

        # 성형 & slew
        send_command(vx, vy, yaw)

    # land & cleanup
