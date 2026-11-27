"""Errors with a stable code and a user-facing message (shown in the extension popup)."""


class AppError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 500):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
