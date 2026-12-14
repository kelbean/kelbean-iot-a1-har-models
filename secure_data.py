"""
Encryption Program to Secure Our Private Data
Securing the Internet of Things
By: Group 6
"""

import base64
import io
import os
import getpass
from pathlib import Path
import pandas as pd
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

PRIVATE_DIR = Path("data/private")
SALT_FILE = PRIVATE_DIR / "salt.bin"
KDF_ITERATIONS = 600_000 # More iterations means slower for an attacker to guess

_fernet = None # Cached so the passphrase is only asked for once

def get_salt(create=False): # Reads the salt or creates a new random one when encrypting
    if SALT_FILE.exists():
        return SALT_FILE.read_bytes()
    if not create:
        raise FileNotFoundError(f"{SALT_FILE} not found. It is needed to decrypt the data.")
    salt = os.urandom(16)
    SALT_FILE.write_bytes(salt)
    return salt

def get_fernet(create_salt=False): # Turn the passphrase into an encryption key
    global _fernet
    if _fernet is None:
        passphrase = os.environ.get("HAR_PASSPHRASE") or getpass.getpass(
            "Before proceeding, please enter the passphrase: "
        )
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=get_salt(create_salt),
            iterations=KDF_ITERATIONS,
        )
        key = base64.urlsafe_b64encode(kdf.derive(passphrase.encode()))
        _fernet = Fernet(key)
    return _fernet

def encrypt_folder(): # Encrypts every plaintext CSV into a .csv.enc file
    fernet = get_fernet(create_salt=True)
    for path in sorted(PRIVATE_DIR.glob("*.csv")):
        encrypted_path = path.with_name(path.name + ".enc")
        encrypted_path.write_bytes(fernet.encrypt(path.read_bytes()))
        print("Encrypted:", path.name, "to", encrypted_path.name)
    print("\nDone.")

def read_private_csv(path): # Encrypted files are decrypted in memory here
    path = Path(path)
    if path.suffix != ".enc":
        return pd.read_csv(path)
    try:
        decrypted = get_fernet().decrypt(path.read_bytes())
    except InvalidToken:
        raise ValueError("Could not decrypt: wrong passphrase, or the file was modified.")
    return pd.read_csv(io.BytesIO(decrypted))

if __name__ == "__main__":
    encrypt_folder()