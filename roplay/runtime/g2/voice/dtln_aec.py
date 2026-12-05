"""DTLN-aec: a small neural echo canceller (two LSTM stages), streaming, 8 ms hop.

Model and reference loop: https://github.com/breizhn/DTLN-aec (MIT), the same family AgiBot's G2
agent runs on its voice board (``dtln_aec_128_*``). Input: one mic signal and the loudspeaker
reference, both 16 kHz mono float; output: the mic with the loudspeaker's echo removed.

    aec = DtlnAec("/path/dtln_aec_128")   # loads dtln_aec_128_1.tflite + dtln_aec_128_2.tflite
    clean = aec(mic_block, ref_block)      # any block length; output lags input by 384 samples
"""

from __future__ import annotations

import numpy as np

BLOCK, SHIFT = 512, 128


def _interpreter(path: str):
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:  # full TensorFlow / ai-edge-litert
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter
    it = Interpreter(model_path=path, num_threads=1)
    it.allocate_tensors()
    return it


class DtlnAec:
    def __init__(self, prefix: str):
        self.m1, self.m2 = _interpreter(prefix + "_1.tflite"), _interpreter(prefix + "_2.tflite")
        self.i1, self.o1 = self.m1.get_input_details(), self.m1.get_output_details()
        self.i2, self.o2 = self.m2.get_input_details(), self.m2.get_output_details()
        self.s1 = np.zeros(self.i1[1]["shape"], np.float32)
        self.s2 = np.zeros(self.i2[1]["shape"], np.float32)
        self.inb = np.zeros(BLOCK, np.float32)
        self.refb = np.zeros(BLOCK, np.float32)
        self.outb = np.zeros(BLOCK, np.float32)
        self.pend_x = np.zeros(0, np.float32)
        self.pend_r = np.zeros(0, np.float32)

    def block(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        """One hop: SHIFT new mic and reference samples -> SHIFT output samples."""
        self.inb[:-SHIFT], self.inb[-SHIFT:] = self.inb[SHIFT:], x
        self.refb[:-SHIFT], self.refb[-SHIFT:] = self.refb[SHIFT:], r
        spec = np.fft.rfft(self.inb)
        mag = np.abs(spec).reshape(1, 1, -1).astype(np.float32)
        rmag = np.abs(np.fft.rfft(self.refb)).reshape(1, 1, -1).astype(np.float32)
        self.m1.set_tensor(self.i1[0]["index"], mag)
        self.m1.set_tensor(self.i1[2]["index"], rmag)
        self.m1.set_tensor(self.i1[1]["index"], self.s1)
        self.m1.invoke()
        mask = self.m1.get_tensor(self.o1[0]["index"])
        self.s1 = self.m1.get_tensor(self.o1[1]["index"])
        est = np.fft.irfft(spec * mask.reshape(-1)).reshape(1, 1, -1).astype(np.float32)
        self.m2.set_tensor(self.i2[1]["index"], self.s2)
        self.m2.set_tensor(self.i2[0]["index"], est)
        self.m2.set_tensor(self.i2[2]["index"], self.refb.reshape(1, 1, -1))
        self.m2.invoke()
        out = self.m2.get_tensor(self.o2[0]["index"]).reshape(-1)
        self.s2 = self.m2.get_tensor(self.o2[1]["index"])
        self.outb[:-SHIFT], self.outb[-SHIFT:] = self.outb[SHIFT:], 0.0
        self.outb += out
        return self.outb[:SHIFT].copy()

    def __call__(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        self.pend_x = np.concatenate([self.pend_x, np.asarray(x, np.float32)])
        self.pend_r = np.concatenate([self.pend_r, np.asarray(r, np.float32)])
        n = len(self.pend_x) // SHIFT
        out = [self.block(self.pend_x[k * SHIFT:(k + 1) * SHIFT], self.pend_r[k * SHIFT:(k + 1) * SHIFT])
               for k in range(n)]
        self.pend_x, self.pend_r = self.pend_x[n * SHIFT:], self.pend_r[n * SHIFT:]
        return np.concatenate(out) if out else np.zeros(0, np.float32)
