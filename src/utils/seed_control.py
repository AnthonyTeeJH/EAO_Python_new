# src/utils/seed_control.py
# 隨機種子管理

import random
import numpy as np

class SeedControl:
    """
    控制全局隨機種子，確保可重現性。
    用法：
        seed_ctrl = SeedControl(seed)
        seed_ctrl.set_seed()
    """
    def __init__(self, seed: int):
        self.seed = seed

    def set_seed(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
