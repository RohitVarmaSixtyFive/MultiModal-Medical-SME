import logging
import os
import sys

def setup_logger():
    """
    Sets up a comprehensive logger that writes to both
    a file (logs/pipeline.log) and the console.
    """
    # Define project root and log directory
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    log_dir = os.path.join(project_root, "logs")
    log_file = os.path.join(log_dir, "pipeline.log")

    # Create log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    # Get the root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO) # Set the minimum level to log

    # Prevent duplicate handlers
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
    # This handler prints logs (INFO and above) to the console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter("%(levelname)s: %(message)s")
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

# --- Initial Setup ---
# Set up the logger as soon as this module is imported
setup_logger()