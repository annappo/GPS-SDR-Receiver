#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2023 Andreas Naber <annappo@web.de>
# SPDX-License-Identifier: GPL-3.0-only

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from gpsglob import RTL_SDR,AIRSPY,RTL_SMP_RATES,SPY_SMP_RATES,DATA_PATH
import asyncio
import numpy as np
import time
from datetime import datetime
from rtlsdr import RtlSdr
import devlib as dev
from collections import deque
import signal
import linecache
import os
import platform
import argparse

NOW = datetime.now().strftime('%y%m%d_%H%M')

# --- parameters to be set ----------------------------------------------------

#RECEIVER = RTL_SDR
RECEIVER = AIRSPY        # RTL_SDR or AIRSPY
MEAS_TIME = 5*60          # in seconds
SMP_RATE = 10000        # in kSPS
                          # RTL_SDR    : 2048, 2304, or 2400 ; 2 bytes/sample
                          # Airspy R2  : 2500, 6000, or 10000; 4 bytes/sample
                          # Airspy Mini: 3000, 6000, or 10000; 4 bytes/sample
NO_SAMPLES = 64*1024     # requested number of samples per stream
                          # RTL_SDR: must be a multiple of 512 = 2^9
                          # AIRSPY : should be multiple of 65536 = 2^16
RTL_FREQ_CORR = 0         # for RTL_SDR: typically with -2 to 2 (in ppm)

# --- file to be saved ---
RECV,SUFFIX = ('rtl','iq8') if RECEIVER==RTL_SDR else ('spy','iq16')
FILENAME = DATA_PATH + f'{RECV}{SMP_RATE}_{NOW}.{SUFFIX}'


# --- fixed parameter values --------------------------------------------------

GPS_FREQ_L1 = 1575.42e6  # in Hz, L1 band of GPS

# --- RTL_SDR --------------

SDR_GAIN = 50            # tuner gain in dB
SDR_BANDWIDTH = 0        # tuner bandwidth

# --- Airspy ---------------

RF_BIAS    =  1          # bias-tee, 0 .. 1
BIT_PACK   =  1          # bit packing 3 * 12 bit --> 2 * 16 bit
NO_BIT_PACK = 0          # no bit packing
LNA_GAIN   = 14          # default 14;  tuner gain, 0 .. 15 (1. stage)
MIXER_GAIN = 12          # default 12; mixer gain, 0 .. 15 (2. stage)
VGA_GAIN   = 13          # default 13; general gain 0.. 15 (before ADC)


# === Global variables =======================================================

MEAS_RUNNING = True         # all processes are stopped after setting False
ASYNCIO_SLEEP_TIME = 1.e-4  # value must be > 0 in POSIX

# --- data buffer ---------

MAXBUFSIZE = 8              # max. number of buffer slots for sample streams
BUFFER = deque([], maxlen=MAXBUFSIZE)
                            # doubly ended queue; faster than list
NBUF = 0                    # currently used buffer slots
BUFSKIP = 0                 # counts number of skipped data streams
                            # due to buffer overflows

# -------- use of Ctrl-C & Ctrl-Break ----------------------------------------

OS = platform.system()  # Windows, Linux and MacOS ("Darwin") are supported

def stopMeas(signal, frame):
    global MEAS_RUNNING
    
    MEAS_RUNNING = False
    if OS == 'Windows':
        print('CTRL-BREAK pressed')
    else:
        print('Ctrl-C pressed')

# start signal handler
if OS == 'Windows':
    signal.signal(signal.SIGBREAK, stopMeas)
else:
    signal.signal(signal.SIGINT, stopMeas)


# -------- Check filename ---------------------------------------------------

def is_valid_filename(filename):
    try:
        with open(filename, 'x') as f:
            pass
        os.remove(filename)
        return True
    except (OSError, ValueError):
        return False


# ------- Exception handling & Output ----------------------------------------

def printException():
    exc_type, exc_obj, tb = sys.exc_info()
    f = tb.tb_frame
    lineno = tb.tb_lineno
    filename = f.f_code.co_filename
    linecache.checkcache(filename)
    line = linecache.getline(filename, lineno, f.f_globals)
    print('EXCEPTION IN ({}, LINE {} "{}"): {}'\
          .format(filename, lineno,line.strip(), exc_obj))


# -------- Buffer ------------------------------------------------------------

def pushToBuffer(data):
    global BUFFER,NBUF,BUFSKIP

    if data is dev.DROPPED:
        BUFSKIP += 1

    else:
        if NBUF >= MAXBUFSIZE:
            BUFFER.clear()
            NBUF = 0
            BUFSKIP += MAXBUFSIZE

        BUFFER.append(data)
        NBUF += 1


def pullFromBuffer():
    global BUFFER,NBUF,BUFSKIP

    try:
        data = BUFFER.popleft()
        NBUF -= 1
        skip = BUFSKIP
        BUFSKIP = 0
    except IndexError:
        data = []
        skip = 0

    return data,skip


# ----------- Streaming real-time data ---------------------------------------

async def streamLive():
    global MEAS_RUNNING
    
    sdrClosed = False
    measTimeout = False

    if RECEIVER == RTL_SDR:
        try:
            sdr = RtlSdr()
            sdr.set_bias_tee(True)
            sdr.sample_rate = SMP_RATE*1000
            if RTL_FREQ_CORR != 0:
                sdr.freq_correction = RTL_FREQ_CORR
            sdr.center_freq = GPS_FREQ_L1
            sdr.gain = SDR_GAIN
            sdr.bandwidth = SDR_BANDWIDTH
        except Exception as e:
            print(e)
            MEAS_RUNNING = False
            return

        # see librtlsdr/rtlsdr.h: samples must be multiple of 512
        # and should be a multiple of 16384 (URB size)
        start_time = time.perf_counter()
        end_time = start_time+MEAS_TIME
        sno = 0
        try:
            async for samples in sdr.stream(num_samples_or_bytes=2*NO_SAMPLES,
                                            format='bytes'):
                sno += 1
                data = np.asarray(samples,dtype=np.uint8) # 2 bytes per sample
                pushToBuffer(data)
                if time.perf_counter()>end_time:
                    MEAS_RUNNING = False
                if not MEAS_RUNNING:
                    await sdr.stop()
                    sdr.close()
                    sdrClosed = True
        except Exception as e:
            print(e)
            MEAS_RUNNING = False

    if RECEIVER == AIRSPY:
        try:
            sdr = dev.Airspy()
            bitPacking = BIT_PACK if SMP_RATE > 6000 else NO_BIT_PACK
            sdr.set_packing(bitPacking)
            sdr.set_rf_bias(RF_BIAS)
            sdr.set_sample_type(dev.AIRSPY_SAMPLE_INT16_IQ)
            sdr.set_samplerate(SMP_RATE*1000)
            sdr.set_frequency(GPS_FREQ_L1)
            sdr.set_lna_gain(LNA_GAIN)
            sdr.set_mixer_gain(MIXER_GAIN)
            sdr.set_vga_gain(VGA_GAIN)
        except Exception as e:
            print(e)
            MEAS_RUNNING = False
            return

        sdr.start_rx()
        start_time = time.perf_counter()
        end_time = start_time+MEAS_TIME

        try:
            while MEAS_RUNNING:
                samples = sdr.get_samples(NO_SAMPLES)
                if samples is not None:
                    pushToBuffer(samples)
                else:
                    await asyncio.sleep(ASYNCIO_SLEEP_TIME)

                if time.perf_counter()>end_time:
                    MEAS_RUNNING = False

        except Exception as e:
            print(e)
            MEAS_RUNNING = False
        finally:
            sdr.stop_rx()
            sdr.close()
            sdrClosed = True


# ------- main - process data  -----------------------------------------------

async def processData():
    global MEAS_RUNNING

    print(f"\nRecording started: {RECEIVER}, "
          f"{SMP_RATE/1e3:.3f} MSPS, "
          f"max. {MEAS_TIME} s",
          '' if RECEIVER==AIRSPY else f', {RTL_FREQ_CORR} ppm')

    start_time = time.time()
    t0 = 0
    droppedData = 0
    bytes_written = 0
    
    try:
        f1 = open(FILENAME,'wb', buffering=1024*1024) # default is 131072
        while MEAS_RUNNING or NBUF>0:

            if NBUF >= 1:
                data,drop = pullFromBuffer()
                droppedData += drop*NO_SAMPLES
                data.tofile(f1)
                bytes_written += data.nbytes
                
                t1 = time.time()
                if t1-t0 >= 0.5:
                    print(f"\r  {t1-start_time:6.1f}s | "
                          f"{bytes_written/1e6:8.1f} MB written | "
                          f"{NBUF} buffers in use | "
                          f"{droppedData} samples dropped",
                          end="", flush=True)
                    t0 = t1

            await asyncio.sleep(ASYNCIO_SLEEP_TIME)

    except BaseException as err:
        printException()
    finally:
        f1.close()
        MEAS_RUNNING = False

    if bytes_written == 0:
        os.remove(FILENAME)
    else:
        print()
        print(f"Finished. {bytes_written/1e6:.1f} MB written to {FILENAME}")
        if droppedData:
            print(f"NOTE: {droppedData} samples were lost. This may cause errors in the data evaluation.")
    print()


# --------------- Main -------------------------------------------------------

async def main():
    loop = asyncio.get_event_loop()
    task2 = loop.create_task(processData())
    task1 = loop.create_task(streamLive())

    await task2
    await asyncio.wait_for(task1,1)


# -------- start here --------------------------------------------------------

if __name__ == "__main__":

    rtlRates = ",".join(map(str, RTL_SMP_RATES))
    spyRates = ",".join(map(str, SPY_SMP_RATES))

    parser = argparse.ArgumentParser(
        description = 'saves GPS signals received from an RTL-SDR '
                      'or Airspy device as binary IQ data in an output file.',
        epilog = 'default values: t=5 min, c=0 ppm, '
                 'f=data/<receiver>_<rate>_<datetime>.iq<xx>')
                      
    parser.add_argument("-r",metavar='RECEIVER',type=str.upper,required=True,
                        help=f"supported receivers are '{RTL_SDR}' and '{AIRSPY}'")
    parser.add_argument("-s",metavar='SAMPLE-RATE',type=int,required=True,
                        help="sample rate (in kSPS)")
    parser.add_argument("-c",metavar='FREQ-CORR',type=int,default=0,
                        help=f"frequency correction for '{RTL_SDR}' (in ppm)")
    parser.add_argument("-t",metavar='TIME',type=float,default=5,
                        help=f"measurement time (in min)")
    parser.add_argument("-f",metavar="FILENAME", type=str,
                        help="path to file for binary data")

    args = parser.parse_args()

    try:
        if args.r not in (RTL_SDR,AIRSPY):
            raise ValueError(f"unsupported receiver")
        RECEIVER = args.r
            
        if args.r==RTL_SDR and args.s not in RTL_SMP_RATES:
            raise ValueError(f"{args.s} kSPS not supported; "
                             f"valid sample rates are {rtlRates} kSPS")
        if args.r==AIRSPY and args.s not in SPY_SMP_RATES:
            raise ValueError(f"{args.s} kSPS not supported; "
                             f"valid sample rates are {spyRates} kSPS")
        SMP_RATE = args.s

        if (args.c<-5 or args.c>+5):
            raise ValueError("valid range for frequency correction: "
                             "-5 to +5 ppm")
        RTL_FREQ_CORR = args.c

        if (args.t<0.5 or args.t>60):
            raise ValueError("valid range for measurement time "
                             "is from 0.5 to 60 (in min)")
        MEAS_TIME = args.t * 60

        if args.f is not None:
            if not is_valid_filename(args.f):
                raise ValueError("filename is not valid "
                                 "or file already exists")
            FILENAME = args.f
        else:
            recv,sfx = ('rtl','iq8') if RECEIVER==RTL_SDR else ('spy','iq16')
            FILENAME = DATA_PATH + f'{recv}{SMP_RATE}_{NOW}.{sfx}'

    except Exception as e:
        print('error:',e)
        exit(1)

    asyncio.run(main())
