from datetime import datetime
from typing import Any

def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def log_info(message: str, *args: Any) -> None:
    if args:
        message = message.format(*args)
    print(f"[{_ts()}] [INFO] {message}")

def log_warn(message: str, *args: Any) -> None:
    if args:
        message = message.format(*args)
    print(f"[{_ts()}] [WARN] {message}")

def log_error(message: str, *args: Any) -> None:
    if args:
        message = message.format(*args)
    print(f"[{_ts()}] [ERROR] {message}")