import getpass
import hashlib
import secrets

password = getpass.getpass("Enter account password: ")
confirmation = getpass.getpass("Confirm password: ")

if not password or password != confirmation:
    raise SystemExit("Passwords are empty or do not match.")

salt = secrets.token_bytes(16)
password_hash = hashlib.pbkdf2_hmac(
    "sha256",
    password.encode("utf-8"),
    salt,
    310000
).hex()

print("\nCopy this hash into secrets.toml:")
print(salt.hex() + ":" + password_hash)