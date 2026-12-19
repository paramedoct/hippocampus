import base64
import binascii
import json
import struct
import tempfile
import zlib
from pathlib import Path
from threading import Lock
from typing import TypedDict

MAX_PROFILE_BYTES = 8 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class Profile(TypedDict):
    display_name: str
    photo_base64: str | None


def validate_png(image: bytes) -> None:
    if not image.startswith(PNG_SIGNATURE):
        raise ValueError("Choose a valid PNG profile photo.")
    data = bytearray()
    offset = len(PNG_SIGNATURE)
    stride = height = 0
    while offset + 12 <= len(image):
        size, kind = struct.unpack_from(">I4s", image, offset)
        end = offset + 12 + size
        if end > len(image):
            break
        payload = image[offset + 8 : end - 4]
        if zlib.crc32(kind + payload) != int.from_bytes(image[end - 4 : end], "big"):
            break
        if offset == len(PNG_SIGNATURE):
            if kind != b"IHDR" or size != 13:
                break
            width, height, depth, color, *methods = struct.unpack(">IIBBBBB", payload)
            if not (1 <= width <= 1600 and 1 <= height <= 900 and depth == 8):
                break
            if color not in (2, 6) or any(methods):
                break
            stride = width * (3 if color == 2 else 4) + 1
        elif kind == b"IDAT":
            data.extend(payload)
        elif kind == b"IEND" and not size and end == len(image):
            decoder = zlib.decompressobj()
            try:
                pixels = decoder.decompress(data, stride * height + 1)
            except zlib.error:
                break
            if (
                decoder.eof and not decoder.unused_data
                and len(pixels) == stride * height
                and all(value <= 4 for value in pixels[::stride])
            ):
                return
            break
        elif kind[:1].isupper():
            break
        offset = end
    raise ValueError("Choose a valid PNG illustration up to 1600 × 900 pixels.")


def parse_profile(payload: object) -> Profile:
    if not isinstance(payload, dict):
        raise ValueError("Expected a profile.")
    name = payload.get("display_name")
    photo = payload.get("photo_base64")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 32:
        raise ValueError("Enter a display name of 1–32 characters.")
    if len(name.strip().splitlines()) != 1 or any(
        0xD800 <= ord(character) <= 0xDFFF for character in name
    ):
        raise ValueError("Enter a display name on one line.")
    if photo is not None:
        if not isinstance(photo, str) or len(photo) >= MAX_PROFILE_BYTES:
            raise ValueError("Invalid profile photo.")
        try:
            image = base64.b64decode(photo, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError("Invalid profile photo.") from error
        validate_png(image)
    return {"display_name": name.strip(), "photo_base64": photo}


class ProfileStore:
    def __init__(self, database: Path) -> None:
        self.path = database.with_suffix(database.suffix + ".profile.json")
        self.lock = Lock()
        try:
            with self.path.open("rb") as source:
                self.current = parse_profile(json.loads(source.read(MAX_PROFILE_BYTES + 1)))
        except (OSError, ValueError, RecursionError):
            self.current = Profile(display_name="hippocampus", photo_base64=None)

    def save(self, changes: object) -> Profile:
        if not isinstance(changes, dict) or not changes or changes.keys() - self.current.keys():
            raise ValueError("Expected a name or illustration.")
        with self.lock:
            profile = parse_profile({**self.current, **changes})
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent, delete=False
            ) as file:
                temporary = Path(file.name)
                try:
                    json.dump(profile, file, ensure_ascii=False)
                    file.close()
                    temporary.replace(self.path)
                finally:
                    temporary.unlink(missing_ok=True)
            self.current = profile
            return profile
