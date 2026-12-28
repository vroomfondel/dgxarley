#!/usr/bin/python3
# Idle RFB client: Xvnc advances its Present clock at 1 Hz unless an authenticated RFB client is connected.
import ctypes
import socket
import struct
import sys
import time

PASSWORD_FILE = "/tmp/hermes-desktop/vncpasswd"
# DesktopSize, ExtendedDesktopSize, DesktopName (Xvnc drops clients without them), Cursor, CompressLevel 1 (no CompareFB).
ENCODINGS = (-223, -308, -307, -239, -255)
FILE_KEY = bytes((23, 82, 107, 6, 35, 78, 88, 7))

crypto = ctypes.CDLL("libcrypto.so.3")


def des(key: bytes, data: bytes, encrypt: bool) -> bytes:
    # RFB uses DES keys with the bit order of every byte reversed.
    schedule = ctypes.create_string_buffer(128)
    crypto.DES_set_key_unchecked(bytes(int(f"{b:08b}"[::-1], 2) for b in key), schedule)
    out = ctypes.create_string_buffer(8)
    result = b""
    for i in range(0, len(data), 8):
        crypto.DES_ecb_encrypt(data[i : i + 8], out, schedule, int(encrypt))
        result += out.raw
    return result


def read(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("connection closed by Xvnc")
        buf += chunk
    return buf


def hold(port: int, password_file: str) -> None:
    with open(password_file, "rb") as f:
        password = des(FILE_KEY, f.read(8), False)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        read(sock, 12)
        sock.sendall(b"RFB 003.008\n")
        if 2 not in read(sock, read(sock, 1)[0]):
            raise ConnectionError("Xvnc offers no VncAuth")
        sock.sendall(b"\x02")
        sock.sendall(des(password, read(sock, 16), True))
        if struct.unpack(">I", read(sock, 4))[0] != 0:
            raise ConnectionError("authentication failed")
        sock.sendall(b"\x01")
        read(sock, struct.unpack(">20xI", read(sock, 24))[0])
        sock.sendall(struct.pack(f">BxH{len(ENCODINGS)}i", 2, len(ENCODINGS), *ENCODINGS))
        print("[desktop] frame clock client connected", flush=True)
        sock.settimeout(None)
        while sock.recv(65536):
            pass
        raise ConnectionError("connection closed by Xvnc")


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5901
    password_file = sys.argv[2] if len(sys.argv) > 2 else PASSWORD_FILE
    last = None
    while True:
        try:
            hold(port, password_file)
        except OSError as e:
            if str(e) != last:
                print(f"[desktop] frame clock client: {e}", file=sys.stderr, flush=True)
                last = str(e)
        time.sleep(3)


if __name__ == "__main__":
    main()
