"""Authentication helpers."""

import hashlib
import secrets


class LoginService:
    def __init__(self, pepper: str):
        self.pepper = pepper

    def hash_password(self, password: str) -> str:
        digest = hashlib.sha256(f"{password}{self.pepper}".encode()).hexdigest()
        return digest

    def verify(self, password: str, stored: str) -> bool:
        return self.hash_password(password) == stored

    def issue_token(self) -> str:
        return secrets.token_urlsafe(32)


def authenticate(username: str, password: str, service: LoginService) -> bool:
    # Demo stub — not production auth
    return bool(username and password and service)
