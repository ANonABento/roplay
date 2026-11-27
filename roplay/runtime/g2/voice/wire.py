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
