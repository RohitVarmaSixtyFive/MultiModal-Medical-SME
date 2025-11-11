import logging
import os
import sys

class DynamicColorFormatter(logging.Formatter):
    """
    A custom log formatter that adds ANSI color codes to console output.
    It checks for a 'color' attribute in the log record (passed via 'extra')
    and falls back to level-based coloring if it's not present.
    """
    # ANSI color codes
    GREY = "\x1b[38;20m"
    GREEN = "\x1b[32m"
    YELLOW = "\x1b[33m"
    RED = "\x1b[31m"
    BOLD_RED = "\x1b[31;1m"
    BLUE = "\x1b[34m"
    CYAN = "\x1b[36m"
    RESET = "\x1b[0m"

    # Map color names to ANSI codes
    COLOR_MAP = {
        'grey': GREY,
        'green': GREEN,
        'yellow': YELLOW,
        'red': RED,
        'bold_red': BOLD_RED,
        'blue': BLUE,
        'cyan': CYAN,
    }

    # Map log levels to ANSI codes (for fallback)
    LEVEL_MAP = {
        logging.ERROR: RED,
        logging.CRITICAL: BOLD_RED,
    }

    def __init__(self, fmt):
        super().__init__()
        self.fmt = fmt

    def format(self, record):
        """
        Applies color formatting based on 'extra' data or log level.
        """
        color_prefix = self.RESET 
        
        if hasattr(record, 'color'):
            color_name = str(record.color).lower()
            color_prefix = self.COLOR_MAP.get(color_name, self.RESET)
        else:
            color_prefix = self.LEVEL_MAP.get(record.levelno, self.RESET)

        log_fmt = color_prefix + self.fmt + self.RESET
        formatter = logging.Formatter(log_fmt)
        return formatter.format(record)
    
def setup_logger():
    """
    Sets up a comprehensive logger that writes to both
    a file (logs/pipeline.log) and the console.
    """
    # Define project root and log directory
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    log_dir = os.path.join(project_root, "logs")
    log_file = os.path.join(log_dir, "pipeline.log")

    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    if logger.hasHandlers():
        return
        
    # --- File Handler ---
    # This handler writes all logs (INFO and above) to the file
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # --- Console Handler ---
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    # console_formatter = logging.Formatter("%(levelname)s: %(message)s")
    console_formatter = DynamicColorFormatter("%(levelname)s: %(message)s")
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

# Set up the logger as soon as this module is imported
setup_logger()
