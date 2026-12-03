# SPDX-FileCopyrightText: Copyright (C) 2026 Andreas Naber <annappo@web.de>
# SPDX-License-Identifier: GPL-3.0-only

import ctypes
import ctypes.util
import queue
import sys
import os
import traceback
from collections import deque
import numpy as np

from gpsglob import DLL_DIR

# ---------------------------------------------------------------------------
# Load libraries
# ---------------------------------------------------------------------------

lib = None

if sys.platform == "win32":

    if hasattr(os, "add_dll_directory"):  # Python 3.8+
        os.add_dll_directory(DLL_DIR)
    for name in ("airspy.dll", "libairspy.dll"):
        try:
            lib = ctypes.CDLL(os.path.join(DLL_DIR, name))
            break
        except OSError:
            continue
else:
    # macOS/Linux
    libpath = ctypes.util.find_library("airspy")
    if libpath:
        lib = ctypes.CDLL(libpath)
    else:
        for p in ("/opt/homebrew/lib/libairspy.dylib",
                  "/usr/local/lib/libairspy.dylib",
                  "/usr/lib/x86_64-linux-gnu/libairspy.so"):
            try:
                lib = ctypes.CDLL(p)
                break
            except OSError:
                continue

if lib is None:
    sys.exit("Libraries for Airspy device not found.")



# ---------------------------------------------------------------------------
# Definitions and class for Airspy devices
# ---------------------------------------------------------------------------

AIRSPY_SUCCESS = 0
AIRSPY_SAMPLE_FLOAT32_IQ = 0
AIRSPY_SAMPLE_FLOAT32_REAL = 1
AIRSPY_SAMPLE_INT16_IQ = 2
AIRSPY_SAMPLE_INT16_REAL = 3
AIRSPY_SAMPLE_UINT16_REAL = 4
AIRSPY_SAMPLE_RAW = 5

SAMPLE_QUEUE_SIZE = 100      # an entry has 65536 samples (numpy.complex64)
DROPPED = 1                  # return value of Airspy.get_samples()

class airspy_device(ctypes.Structure):
    pass

DevicePtr = ctypes.POINTER(airspy_device)

class airspy_transfer(ctypes.Structure):
    _fields_ = [
        ("device",          DevicePtr),
        ("ctx",             ctypes.c_void_p),
        ("samples",         ctypes.c_void_p),
        ("sample_count",    ctypes.c_int),
        ("dropped_samples", ctypes.c_uint64),
        ("sample_type",     ctypes.c_int),
    ]

AIRSPY_CALLBACK=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.POINTER(airspy_transfer))

# --------------------------------
# API functions
# --------------------------------

lib.airspy_open.argtypes = [ctypes.POINTER(DevicePtr)]
lib.airspy_open.restype = ctypes.c_int
lib.airspy_close.argtypes = [DevicePtr]
lib.airspy_close.restype = ctypes.c_int
lib.airspy_set_samplerate.argtypes = [DevicePtr,ctypes.c_uint32]
lib.airspy_set_samplerate.restype = ctypes.c_int
lib.airspy_set_freq.argtypes = [DevicePtr,ctypes.c_uint32]
lib.airspy_set_freq.restype = ctypes.c_int
lib.airspy_set_lna_gain.argtypes = [DevicePtr, ctypes.c_uint8]
lib.airspy_set_lna_gain.restype = ctypes.c_int
lib.airspy_set_mixer_gain.argtypes = [DevicePtr, ctypes.c_uint8]
lib.airspy_set_mixer_gain.restype = ctypes.c_int
lib.airspy_set_vga_gain.argtypes = [DevicePtr, ctypes.c_uint8]
lib.airspy_set_vga_gain.restype = ctypes.c_int
lib.airspy_set_sample_type.argtypes = [DevicePtr,ctypes.c_int]
lib.airspy_set_sample_type.restype = ctypes.c_int
lib.airspy_start_rx.argtypes = [
    DevicePtr,
    AIRSPY_CALLBACK,
    ctypes.c_void_p ]
lib.airspy_start_rx.restype = ctypes.c_int
lib.airspy_stop_rx.argtypes = [DevicePtr]
lib.airspy_stop_rx.restype = ctypes.c_int
lib.airspy_get_samplerates.argtypes = [
    DevicePtr,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint32]
lib.airspy_get_samplerates.restype = ctypes.c_int
lib.airspy_set_lna_agc.argtypes = [DevicePtr, ctypes.c_uint8]
lib.airspy_set_lna_agc.restype = ctypes.c_int
lib.airspy_set_mixer_agc.argtypes = [DevicePtr, ctypes.c_uint8]
lib.airspy_set_mixer_agc.restype = ctypes.c_int
lib.airspy_set_linearity_gain.argtypes = [DevicePtr, ctypes.c_uint8]
lib.airspy_set_linearity_gain.restype = ctypes.c_int
lib.airspy_set_sensitivity_gain.argtypes = [DevicePtr, ctypes.c_uint8]
lib.airspy_set_sensitivity_gain.restype = ctypes.c_int
lib.airspy_set_rf_bias.argtypes = [DevicePtr, ctypes.c_uint8]
lib.airspy_set_rf_bias.restype = ctypes.c_int
lib.airspy_error_name.argtypes = [ctypes.c_int]
lib.airspy_error_name.restype = ctypes.c_char_p
lib.airspy_set_packing.argtypes = [DevicePtr, ctypes.c_uint8]
lib.airspy_set_packing.restype = ctypes.c_int


# --------------------------------
# class
# --------------------------------

class Airspy:

    def __init__(self):
        self.dev_ptr = DevicePtr()
        self.open()
        self.q = queue.Queue(maxsize=SAMPLE_QUEUE_SIZE)
        self._cb = AIRSPY_CALLBACK(self._on_samples)
        self.running = False
        self._closed = False
        self._sample_type = AIRSPY_SAMPLE_FLOAT32_IQ
        self.total_dropped_samples = 0
        self._pending = deque()
        self._pending_len = 0
        self._pending_dropped = 0


    def check(self, result):
        if result != AIRSPY_SUCCESS:
            err = lib.airspy_error_name(result)
            if err is None:
                raise RuntimeError(f"Airspy error {result}")
            raise RuntimeError(err.decode())


    def open(self):
        self.check(
            lib.airspy_open(
                ctypes.byref(self.dev_ptr)
            )
        )


    def close(self):
        if self._closed:
            return
        self.stop_rx()
        lib.airspy_close(self.dev_ptr)
        self._closed = True


    def start_rx(self):
        if self._closed:
            return
        if not self.running:
            self.check(
                lib.airspy_start_rx(self.dev_ptr, self._cb, None)
            )
            self.running = True


    def stop_rx(self):
        if self.running:
            lib.airspy_stop_rx(self.dev_ptr)
            self.running = False


    def _on_samples(self, transfer_ptr):
        try:
            transfer = transfer_ptr.contents
            n = transfer.sample_count                # is 65536 (from airspy.c)
            dropped = int(transfer.dropped_samples)  # is m * 65536
            self.total_dropped_samples += dropped

            if self._sample_type == AIRSPY_SAMPLE_INT16_IQ:
                raw = (ctypes.c_int16 * (n * 2)).from_address(transfer.samples)
                iq = np.frombuffer(raw, dtype=np.int16).reshape(n, 2).copy()
            else:
                raw = (ctypes.c_float * (n * 2)).from_address(transfer.samples)
                iq = np.frombuffer(raw, dtype=np.float32).copy()
                iq = iq.view(np.complex64)                # no copy
                #iq = iq[0::2] + 1j * iq[1::2]

            item = (iq, dropped)
            try:
                self.q.put_nowait(item)
            except queue.Full:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.q.put_nowait(item)
                except queue.Full:
                    pass
        except Exception:
            print("Error in Airspy-Callback:", file=sys.stderr)
            traceback.print_exc()
        return 0


    def get_samples(self, sampleNo):
        """
        Always returns exactly `sampleNo` time units from the data stream
        (i.e., a fixed time interval for a fixed sample rate), in one of
        three possible formats:
            np.ndarray (complex64, length sampleNo)
                   sampleNo consecutive valid IQ samples, no drops
                   within this window. Type depends on sample_type:
                   FLOAT32_IQ: complex64, Shape (sampleNo,)
                   INT16_IQ  : int16,     Shape (sampleNo, 2)
            DROPPED (constant, value 1)
                   At least one drop has occurred within this window.
                   Nevertheless, exactly `sampleNo` time units (dropped
                   samples + any remaining valid samples) were removed
                   from the data stream so that the time base remains exact
                   for subsequent calls. The valid values are NOT copied in
                   this process (no unnecessary work for data that will be
                   discarded anyway).
            None
                   There is not yet enough data (neither values nor
                   reported drops) to fill sampleNo time units.
        """

        # load raw data/dropped data until we have the required sampleNo
        # (length in time)
        try:
            while self._pending_len + self._pending_dropped < sampleNo:
                iq, dropped = self.q.get_nowait()
                self._pending.append([iq, dropped])
                self._pending_len += len(iq)
                self._pending_dropped += dropped
        except queue.Empty:
            pass

        if self._pending_len + self._pending_dropped < sampleNo:
            return None

        remaining = sampleNo
        invalid = False
        out = None
        filled = 0

        while remaining > 0:
            block, dropped = self._pending[0]

            if dropped:
                # dropped data are before valid data
                invalid = True
                take_drop = dropped if dropped < remaining else remaining
                remaining -= take_drop
                self._pending_dropped -= take_drop
                self._pending[0][1] = dropped - take_drop
                if self._pending[0][1] > 0:
                    break  # exit loop; dropped data larger then sampleNo
                continue   # next iteration in while loop

            take = len(block) if len(block) < remaining else remaining
            if not invalid:
                if out is None:
                    if self._sample_type == AIRSPY_SAMPLE_INT16_IQ:
                        out = np.empty((sampleNo,2), dtype=np.int16)
                    else:
                        out = np.empty(sampleNo, dtype=np.complex64)
                out[filled:filled + take] = block[:take]
                filled += take
            remaining -= take
            self._pending_len -= take

            if take == len(block):
                self._pending.popleft()
            else:
                self._pending[0][0] = block[take:]

        return DROPPED if invalid else out


    def latest_block(self):
        block = None
        try:
            while True:
                block,dropped = self.q.get_nowait()
        except queue.Empty:
            pass
        return block


    # possible values depend on model and installed firmware
    def set_samplerate(self, samplerate):
        if not self._closed:
            self.check(
                lib.airspy_set_samplerate(
                    self.dev_ptr,
                    samplerate
                )
            )

    # Parameter value: from 24 MHz to 1.75GHz
    def set_frequency(self, frequency):
        if not self._closed:
            self.check(
                lib.airspy_set_freq(
                    self.dev_ptr,
                    int(frequency)
                )
            )

    # Parameter value: 0..15
    def set_lna_gain(self, lna_gain):
        if not self._closed:
            self.check(
                lib.airspy_set_lna_gain(
                    self.dev_ptr,
                    int(lna_gain)
                )
            )

    # Parameter value: 0..15
    def set_mixer_gain(self, mixer_gain):
        if not self._closed:
            self.check(
                lib.airspy_set_mixer_gain(
                    self.dev_ptr,
                    int(mixer_gain)
                )
            )

    # Parameter value: 0..15
    def set_vga_gain(self, vga_gain):
        if not self._closed:
            self.check(
                lib.airspy_set_vga_gain(
                    self.dev_ptr,
                    int(vga_gain)
                )
            )

    # Parameter value:
    #	0=Disable LNA Automatic Gain Control
    #	1=Enable LNA Automatic Gain Control
    def set_lna_agc(self, lna_agc):
        if not self._closed:
            self.check(
                lib.airspy_set_lna_agc(
                    self.dev_ptr,
                    int(lna_agc)
                )
            )

    # Parameter value:
    #	0=Disable MIXER Automatic Gain Control
    #	1=Enable MIXER Automatic Gain Control
    def set_mixer_agc(self, mixer_agc):
        if not self._closed:
            self.check(
                lib.airspy_set_mixer_agc(
                    self.dev_ptr,
                    int(mixer_agc)
                )
            )

    # Parameter value: 0..21
    def set_linearity_gain(self, linearity_gain):
        if not self._closed:
            self.check(
                lib.airspy_set_linearity_gain(
                    self.dev_ptr,
                    int(linearity_gain)
                )
            )

    # Parameter value: 0..21
    def set_sensitivity_gain(self, sensitivity_gain):
        if not self._closed:
            self.check(
                lib.airspy_set_sensitivity_gain(
                    self.dev_ptr,
                    int(sensitivity_gain)
                )
            )

    # Parameter value: 0 (Disable BiasT) or 1 (Enable BiasT)
    def set_rf_bias(self, rf_bias):
        if not self._closed:
            self.check(
                lib.airspy_set_rf_bias(
                    self.dev_ptr,
                    int(rf_bias)
                )
            )

    def set_sample_type(self, sample_type):
        if not self._closed:
            self.check(
                lib.airspy_set_sample_type(
                    self.dev_ptr,
                    sample_type
                )
            )
            self._sample_type = sample_type


    def get_samplerates(self):
        count = ctypes.c_uint32()
        self.check(
            lib.airspy_get_samplerates(
                self.dev_ptr,
                ctypes.byref(count),
                0
            )
        )
        n = count.value
        values = (ctypes.c_uint32 * n)()
        self.check(
            lib.airspy_get_samplerates(
                self.dev_ptr,
                values,
                n
            )
        )
        return list(values)


    # Parameter value: 0=Disable Packing or 1=Enable Packing
    def set_packing(self, bit_pack):
        if not self._closed:
            self.check(
                lib.airspy_set_packing(
                    self.dev_ptr,
                    int(bit_pack)
                )
            )
