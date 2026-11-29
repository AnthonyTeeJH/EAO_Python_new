# src/utils/logger.py
# 日誌配置

import logging
import os

def setup_logger(name: str, log_file: str, level: int = logging.INFO) -> logging.Logger:
    """
    設定並返回一個 logger。
    會輸出到指定的 log_file 包含時間戳與等級。
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)

    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s')
    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(level)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger
