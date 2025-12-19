# rl_agent.py
import numpy as np
import time

ACTIONS = ('FWD', 'TURN_L', 'TURN_R')

class DQNAgent:
    def __init__(self, use_onnx=True, model_path=None):
        self.use_onnx = use_onnx
        self.model_path = model_path

        self.ort_sess = None
        self.in_name = None
        self.out_name = None

        self.policy_state = {
            'mode': None,
            'until': 0.0,
            'last_switch': 0.0
        }

        self.ACTION_HOLD_MIN = 0.20
        self.TURN_COOLDOWN = 0.25
        self.TURN_DUR = 0.45

        if self.use_onnx:
            self._init_onnx()

    def _init_onnx(self):
        import onnxruntime as ort
        self.ort_sess = ort.InferenceSession(self.model_path,
                                            providers=['CPUExecutionProvider'])
        self.in_name = self.ort_sess.get_inputs()[0].name
        self.out_name = self.ort_sess.get_outputs()[0].name
        print("[RL] ONNX model loaded")

    def preprocess(self, ranges):
        x = np.where(np.isnan(ranges), 0.5, ranges)
        x = np.clip(x, 0.05, 4.0)
        return (x - 0.5) / 3.5

    def infer(self, obs):
        q = self.ort_sess.run(
            [self.out_name],
            {self.in_name: obs.reshape(1, -1).astype(np.float32)}
        )[0].reshape(-1)

        if q.size < 3:
            q = np.pad(q, (0, 3-q.size), 'edge')
        return q

    def decide_action(self, ranges):
        obs = self.preprocess(ranges)
        q = self.infer(obs)
        return ACTIONS[int(np.argmax(q))]

    def step(self, ranges, now):
        act = self.decide_action(ranges)

        ready = (
            now >= self.policy_state['until'] and
            now - self.policy_state['last_switch']
            >= max(self.ACTION_HOLD_MIN, self.TURN_COOLDOWN)
        )

        if ready:
            self.policy_state['mode'] = act
            self.policy_state['last_switch'] = now
            self.policy_state['until'] = (
                now + self.TURN_DUR if act != 'FWD' else now
            )

        return self.policy_state['mode']
