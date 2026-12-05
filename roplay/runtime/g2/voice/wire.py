"""Frame format between the voice-board bridge and the Thor. Stdlib only (copied to the board).

Each frame: 28-byte header + PCM16 payload.
    magic "RPA1" | vad u8 | channels u8 | pad u16 | rate u32 | stream_id u32 | t_wall f64 | nbytes u32
vad follows aimdk_msgs AudioVadStateType: 0 none, 1 begin, 2 processing, 3 end.
"""

import struct

MAGIC = b"RPA1"
HEADER = struct.Struct("<4sBBHIIdI")
VAD_NONE, VAD_BEGIN, VAD_PROC, VAD_END = 0, 1, 2, 3
PORT = 47200  # Thor listens here on the voice VLAN (10.42.0.101)


def pack(vad: int, rate: int, channels: int, stream_id: int, t_wall: float, pcm: bytes) -> bytes:
    return HEADER.pack(MAGIC, vad, channels, 0, rate, stream_id, t_wall, len(pcm)) + pcm


def read_frame(recv_exact):
    """recv_exact(n) -> bytes (raises EOFError at end). Returns (vad, rate, channels, stream_id, t, pcm)."""
    magic, vad, channels, _, rate, stream_id, t, n = HEADER.unpack(recv_exact(HEADER.size))
    if magic != MAGIC:
        raise ValueError(f"bad frame magic {magic!r}")
    return vad, rate, channels, stream_id, t, recv_exact(n)


# -- front-end events (voice board -> Thor) and commands (Thor -> voice board) ------------------
# Each message: magic "RPE1" | json length u32 | pcm length u32, then the UTF-8 JSON, then
# float32 little-endian samples (16 kHz mono) if any.
EV_MAGIC = b"RPE1"
EV_HEADER = struct.Struct("<4sII")
EV_PORT = 47201


def pack_event(msg: dict, pcm: bytes = b"") -> bytes:
    import json

    j = json.dumps(msg, separators=(",", ":")).encode()
    return EV_HEADER.pack(EV_MAGIC, len(j), len(pcm)) + j + pcm


def read_event(recv_exact):
    """-> (dict, pcm bytes)."""
    import json

    magic, nj, npcm = EV_HEADER.unpack(recv_exact(EV_HEADER.size))
    if magic != EV_MAGIC:
        raise ValueError(f"bad event magic {magic!r}")
    return json.loads(recv_exact(nj)), (recv_exact(npcm) if npcm else b"")


def recv_exact_fn(sock):
    def recv_exact(n):
        b = bytearray()
        while len(b) < n:
            c = sock.recv(n - len(b))
            if not c:
                raise EOFError
            b += c
        return bytes(b)
    return recv_exact
