# src/utils/debugger.py

from config.default_config import GA_CONFIG

class Debugger:
    """
    Utility class to manage detailed evaluation progress outputs.
    Controlled by 'debug_mode' flag in GA_CONFIG.
    """
    _instance = None
    
    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.enabled = GA_CONFIG.get('debug_mode', False)

    def print_progress(self, message, end="\n", flush=False):
        """Prints detailed progress if debug mode is enabled."""
        if self.enabled:
            print(message, end=end, flush=flush)
            
    def clear_progress(self):
        """Clears the progress line if debug mode is enabled."""
        if self.enabled:
            print("\r" + " "*100 + "\r", end="", flush=True)

# Global access point
debugger = Debugger.get_instance()
