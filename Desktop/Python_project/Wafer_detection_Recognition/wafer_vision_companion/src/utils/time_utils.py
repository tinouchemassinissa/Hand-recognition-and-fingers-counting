import datetime

def get_current_timestamp() -> str:
    """Returns filesystem-safe ISO-like timestamp string."""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

def get_session_id() -> str:
    """Returns a simplified timestamp for session tracking."""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
