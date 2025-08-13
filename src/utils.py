import yaml
import logging
import os

def load_config(path: str) -> dict:
    """
    Load a YAML configuration file from the given path.

    Args:
        path: Path to the YAML config file.

    Returns:
        A dictionary of configuration values.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_logger(log_file: str) -> logging.Logger:
    """
    Create and configure a logger that writes to both console and a file.

    Args:
        log_file: Path to the log file. Directory will be created if it doesn't exist.

    Returns:
        A configured logging.Logger instance.
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger("LogoRecognizer")
    logger.setLevel(logging.INFO)

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # Formatter
    fmt = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)

    # Avoid duplicate handlers
    if not logger.handlers:
        logger.addHandler(fh)
        logger.addHandler(ch)

    return logger
