# SPDX-FileCopyrightText: Copyright (C) 2023 Andreas Naber <annappo@web.de>
# SPDX-License-Identifier: GPL-3.0-only

from gpsglob import (
    RECEIVER,RTL_SDR,AIRSPY_R2,NO_CODES,LIVE_MEAS,MEAS_TIME,SKIP_DATA,
    MAX_SAT,EXCLUDE_SAT,SAVE_PICKLE,SEND_OVER_UDP,BIN_DATA,RTL_FREQ_CORR,
    CORR_AVG,CORR_MIN,SWEEP_CORR_AVG,UDP_IP,UDP_PORT,UDP_PORT_2,UDP_BUFSIZE_2,
    SMP_RATE,SMP_CODE,SMP_STREAM,DATA_PATH
    )
import asyncio
import numpy as np
import scipy as sp
from scipy.fft import fft, ifft
import time
from datetime import datetime
import gpslib
from rtlsdr import RtlSdr
import devlib as dev
import multiprocessing as mp
import json
import pickle
import socket
import errno
from collections import deque
import signal
import linecache
import sys
import platform
import argparse


# ======== global variables ==================================================
# Only variables in gpsglob.py are intended for customization.

MY_FLOAT = np.float32
MY_COMPLEX = np.complex64

MEAS_RUNNING = True         # all processes are stopped after setting False
CLOSE_RECV = False          # if True, close application
BIN_PATH = DATA_PATH        # for IQ and pickle data

NO_CODES_LST = (8,10,12,16,20,24,30,40,48,50) # list of available NO_CODES

ASYNCIO_SLEEP_TIME = 1.e-4  # value must be > 0 in POSIX
UDP_SLEEP_TIME = 0.5        # in sec; gpseval loop must be faster (gui update)
SMP_TIME = np.int64(0)      # in units of 1/SMP_RATE, ~0.5us; increased by
                            # number of samples SMP_STREAM with each stream;
                            # timestamp for first value in data array
SEC_TIME = np.linspace(1,SMP_STREAM,SMP_STREAM,endpoint=True,
                       dtype=MY_FLOAT)/SMP_RATE
                            # array of sample times in s;
                            # used in demodDoppler for frequency sweep
SAT_ALL = list(range(1,33)) # currently active GPS satellites (PRN)
RESULT_LIST = []            # only used if SAVE_PICKLE = True
SWEEP_IT = 40               # max. sweep iterations for search of doppler freq
                            # in single satellite in case the time limit fails
SWEEP_ALL_IT = 20           # the same for global search of visible satellites
SWEEP_ALL_DT = 0.7*NO_CODES if NO_CODES>12 else 0.5*NO_CODES
                            # in ms; limits time for single sweep iteration to
                            # below length of sample stream (NO_CODES in ms)
MIN_FREQ = -5000.0          # Hz; lowest doppler frequency
MAX_FREQ = +5000.0          # Hz; highest doppler frequency
STEP_FREQ = 200             # Hz; step size for searching


def updateGlobals(measParams):
    global SMP_STREAM,SWEEP_ALL_DT,SEC_TIME,FFT_CACODE

    calcFFT = (SMP_CODE != measParams['SMP_CODE'])

    for name in measParams:
        if name in globals():
            globals()[name] = measParams[name]

    SMP_STREAM = NO_CODES*SMP_CODE            # not in measParam
    SWEEP_ALL_DT = 0.7*NO_CODES if NO_CODES>12 else 0.5*NO_CODES
    SEC_TIME = np.linspace(1,SMP_STREAM,SMP_STREAM,endpoint=True,
                           dtype=MY_FLOAT)/SMP_RATE
    if calcFFT:
        FFT_CACODE = calcCacodesFFT(SMP_CODE)


# --- SDR: general settings --------------------------------------------------

GPS_FREQ_L1 = 1575.42e6  # in Hz, L1 band of GPS

# --- RTL_SDR ----------------------------------------------------------------

SDR_GAIN = 50               # tuner gain in dB
SDR_BANDWIDTH = 0           # tuner bandwidth

# --- Airspy R2 --------------------------------------------------------------

RF_BIAS    =  1            # bias-tee, 0 .. 1
LNA_GAIN   = 14            # default 14;  tuner gain, 0 .. 15 (1. stage)
MIXER_GAIN = 12            # default 12; mixer gain, 0 .. 15 (2. stage)
VGA_GAIN   = 13            # default 13; general gain 0.. 15 (before ADC)

FIR_FILTER = True          # (1) aliasing filter for decimation mode (5000kHz)
                           # filter reduces noise but needs processing power

# --- variables for data buffer ---------------------------------------------

MAXBUFSIZE = 16             # max. number of buffer slots for samples
BUFFER = deque([], maxlen=MAXBUFSIZE)
                            # doubly ended queue; faster than list
NBUF = 0                    # currently used buffer slots
BUFSKIP = 0                 # counts number of skipped data streams
                            # due to buffer overflows

# -------- use of Ctrl-C & Ctrl-Break ----------------------------------------

OS = platform.system()  # currently Windows and Linux are supported

def stopMeas(signal, frame):
    global MEAS_RUNNING,CLOSE_RECV
    MEAS_RUNNING,CLOSE_RECV = False,True
    if OS == 'Windows':
        print('CTRL-BREAK pressed')
    else:
        print('Ctrl-C pressed')

# start signal handler
if OS == 'Windows':
    signal.signal(signal.SIGBREAK, stopMeas)
else:
    signal.signal(signal.SIGINT, stopMeas)

# -------- calculate FFT of all CA codes  ------------------------------------

def calcCacodesFFT(smpCode):
    fftCacodes = [0]               # position in list is PRN;
                                   # first PRN in SAT_ALL is 1
    for sat in SAT_ALL:            # FFTs for correlation in sweepFreqeuncy
        fftCacodes.append(fft(gpslib.GPSCacode(sat,smpCode)))

    return fftCacodes

# -------- start conditions---------------------------------------------------

def setStartConditions():
    global RESULT_LIST,MEAS_RUNNING,SMP_TIME,BUFFER,NBUF,BUFSKIP

    MEAS_RUNNING = True
    SMP_TIME = np.int64(0)
    RESULT_LIST = []
    BUFFER.clear()
    NBUF = 0
    BUFSKIP = 0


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


# ----------- FIR-Fiter for data decimation at high sample rates --------------

def design_fir_lowpass(sample_rate,f_pass,f_stop,ripple_db=0.5,atten_db=60):
    """
    Designs a linear-phase FIR low-pass filter (Parks-McClellan/Remez)
    with a freely selectable passband edge and a fixed stopband edge, with
    automatic (iterative) search for the minimum required number of taps.
    """
    delta_f = f_stop - f_pass
    if delta_f <= 0:
        raise ValueError("f_stop must be larger than f_pass.")

    delta_pass = (10**(ripple_db/20) - 1) / (10**(ripple_db/20) + 1)
    delta_stop = 10**(-atten_db/20)

    n_est = int((atten_db - 7.95) / (14.36 * delta_f / sample_rate)) + 1
    n = max(n_est - 20, 5) | 1

    for _ in range(300):
        n |= 1
        h = sp.signal.remez(n, [0, f_pass, f_stop, sample_rate/2], [1, 0],
                          weight=[1/delta_pass, 1/delta_stop], fs=sample_rate)
        w, H = sp.signal.freqz(h, worN=4000, fs=sample_rate)
        pass_mask = w <= f_pass
        stop_mask = w >= f_stop
        max_pass_ripple_db = 20*np.log10(np.max(np.abs(np.abs(H[pass_mask]) \
                                         - 1)) + 1e-16)
        max_stop_db = 20*np.log10(np.max(np.abs(H[stop_mask])) + 1e-16)
        if max_pass_ripple_db <= ripple_db and max_stop_db <= -atten_db:
            return h
        n += 2
    raise RuntimeError("design_fir_lowpass does nor converge.")


class FIRDecimator:
    """
    Decimates a continuous complex baseband IQ data stream (e.g., complex64) by
    a factor of 2, using a linear-phase FIR filter for alias suppression.
    Efficiency: Polyphase decomposition into two subfilters (half the number of
    taps, half the rate) instead of “filter fully, then discard” -> approx. 2x
    less computational effort. Streaming via lfilter with persistent zi state.
    """

    def __init__(self, sample_rate, f_pass,
                 f_stop=None,
                 ripple_db=0.5,
                 atten_db=60):
        self.sample_rate = sample_rate
        if f_stop is None:
            f_stop = sample_rate / 4.0
        if f_stop > sample_rate / 4.0 + 1e-6:
            raise ValueError("FIRDecimator: f_stop larger than sample_rate/4.")

        h = design_fir_lowpass(sample_rate,f_pass,f_stop,ripple_db,atten_db)
        if len(h) % 2 == 0:
            h = sp.signal.remez(len(h)+1, [0, f_pass, f_stop, sample_rate/2],\
                                          [1, 0], fs=sample_rate)

        self.h = h
        self.numtaps = len(h)
        self.f_pass = f_pass
        self.f_stop = f_stop
        self.group_delay_samples = (self.numtaps - 1) / 2

        self.h_even = h[0::2].astype(np.float64)
        self.h_odd = h[1::2].astype(np.float64)

        self._zi_even = (sp.signal.lfilter_zi(self.h_even,
                         [1.0]) * 0).astype(np.complex64)
        self._zi_odd = (sp.signal.lfilter_zi(self.h_odd, \
                                             [1.0]) * 0).astype(np.complex64)
        self._last_odd_branch_sample = np.complex64(0)

    def process(self, x):
        x = np.asarray(x, dtype=np.complex64)
        if len(x) % 2 != 0:
            raise ValueError("FIRDecimator: need even block length.")
        if len(x) == 0:
            return x

        x_even = x[0::2]
        x_odd = x[1::2]
        a, self._zi_even = sp.signal.lfilter(self.h_even, [1.0],
                                             x_even, zi=self._zi_even)
        b, self._zi_odd = sp.signal.lfilter(self.h_odd, [1.0], x_odd,
                                            zi=self._zi_odd)
        b_delayed = np.empty_like(b)
        b_delayed[0] = self._last_odd_branch_sample
        b_delayed[1:] = b[:-1]
        self._last_odd_branch_sample = b[-1]

        y = a + b_delayed
        return y.astype(np.complex64)

    def reset(self):
        self._zi_even = self._zi_even * 0
        self._zi_odd = self._zi_odd * 0
        self._last_odd_branch_sample = np.complex64(0)


# ----------- Streaming real-time data ---------------------------------------

async def streamLive():
    global MEAS_RUNNING

    measTime = MEAS_TIME if MEAS_TIME > 0 else 1E6

    if RECEIVER == RTL_SDR:
    
        try:
            sdr = RtlSdr()
        except Exception as e:
            print(e)
            MEAS_RUNNING = False
            return
            
        sdr.set_bias_tee(True)
        sdr.sample_rate = SMP_RATE
        if RTL_FREQ_CORR != 0:
            sdr.freq_correction = RTL_FREQ_CORR
        sdr.center_freq = GPS_FREQ_L1
        sdr.gain = SDR_GAIN
        sdr.bandwidth = SDR_BANDWIDTH

        sdrClosed = False
        measTimeout = False
        loop = asyncio.get_running_loop()
        start_time = loop.time()
        end_time = start_time+measTime

        # see librtlsdr/rtlsdr.h: buffer length must be multiple of 512
        # and should be a multiple of 16384 (URB size)
        # for SMP_CODE = 2400 only NO_CODES in n*8 fulfills this
        smpStream = (SMP_STREAM // 512) * 512
        smpPending = np.array([],dtype=np.complex64)
        skipStreams = int(1000*SKIP_DATA/NO_CODES)  # no longer exact (~1ms)

        sno = 0
        try:
            async for samples in sdr.stream(num_samples_or_bytes=smpStream,
                                            format='samples'):
                sno += 1
                if sno > skipStreams:

                    if smpStream==SMP_STREAM:
                        pushToBuffer(samples)

                    else:
                        smpPending = np.concatenate((smpPending,samples))
                        if len(smpPending) >= SMP_STREAM:
                            samples = smpPending[:SMP_STREAM]
                            smpPending = smpPending[SMP_STREAM:]
                            pushToBuffer(samples)

                if loop.time()>end_time:
                    MEAS_RUNNING = False
                    print('Timeout')
                if not MEAS_RUNNING:
                    print('sdr to stop ..')
                    await sdr.stop()
                    print('sdr stopped')
                    sdr.close()
                    sdrClosed = True
                    print('sdr closed')
        except:
            print('Exception from sdr.stop')
        finally:
            MEAS_RUNNING = False
            if not sdrClosed:
                print('sdr to close ..')
                #sdr.close()
                #print('sdr closed')

    if RECEIVER == AIRSPY_R2:
    
        try:
            sdr = dev.Airspy()
        except Exception as e:
            print(e)
            MEAS_RUNNING = False
            return

        factor = 1
        if SMP_CODE==5000:
            factor = 2
            if FIR_FILTER:
                dec = FIRDecimator(2*SMP_RATE, f_pass=1.5e6)
        sdr.set_rf_bias(RF_BIAS)
        sdr.set_sample_type(dev.AIRSPY_SAMPLE_FLOAT32_IQ)
        sdr.set_samplerate(factor*SMP_RATE)
        sdr.set_frequency(GPS_FREQ_L1)
        sdr.set_lna_gain(LNA_GAIN)
        sdr.set_mixer_gain(MIXER_GAIN)
        sdr.set_vga_gain(VGA_GAIN)

        sdrClosed = False
        measTimeout = False
        loop = asyncio.get_running_loop()
        start_time = loop.time()
        end_time = start_time+measTime
        skipStreams = int(1000*SKIP_DATA/NO_CODES)
        sno = 0
        sdr.start_rx()

        try:
            while MEAS_RUNNING:
                sno += 1
                samples = sdr.get_samples(factor*SMP_STREAM)
                if samples is not None:
                    if sno>skipStreams:
                        if SMP_CODE==5000 and samples is not dev.DROPPED:
                            if FIR_FILTER:
                                samples = dec.process(samples)
                            else:
                                samples = samples[0::2]
                        pushToBuffer(samples)
                else:
                    await asyncio.sleep(ASYNCIO_SLEEP_TIME)

                if loop.time()>end_time:
                    MEAS_RUNNING = False
                    print('Timeout')

        except Exception as e:
            print(e)
            MEAS_RUNNING = False

        finally:
            sdr.stop_rx()
            print('sdr stopped')
            sdr.close()
            sdrClosed = True


# ----------- Streaming saved data (2 or 4 byte IQ) --------------------------


async def streamData(path,dataFile):
    global MEAS_RUNNING
    k = 0
    try:
        statusMsg = ''
        measTimeout = False
        loop = asyncio.get_running_loop()
        start_time = loop.time()
        measTime = MEAS_TIME if MEAS_TIME > 0 else 1E6
        end_time = start_time+measTime
        skipStreams = int(1000*SKIP_DATA/NO_CODES)

        if RECEIVER==RTL_SDR:
            with open(path+dataFile,'rb') as f1:
                while k <= skipStreams:
                    byteData = np.fromfile(f1,dtype=np.uint16,
                                           count=SMP_STREAM)
                    k += 1
                while MEAS_RUNNING:
                    if NBUF < 1:
                        byteData = np.fromfile(f1,dtype=np.uint16,
                                               count=SMP_STREAM)
                        if len(byteData)==SMP_STREAM:
                            im,re = np.divmod(byteData,256)
                            samples = np.asarray(
                                    re+1j*im,dtype=np.complex64)/127.5-(1+1j)
                            pushToBuffer(samples)
                        else:
                            MEAS_RUNNING = False
                            statusMsg = 'EOF'
                        if (loop.time()>end_time):
                            statusMsg = 'Timeout'
                            MEAS_RUNNING = False
                    await asyncio.sleep(ASYNCIO_SLEEP_TIME)

        if RECEIVER==AIRSPY_R2:
            factor = 1
            if SMP_CODE==5000:
                factor = 2
                if FIR_FILTER:
                    dec = FIRDecimator(2*SMP_RATE, f_pass=1.5e6)

            with open(path+dataFile,'rb') as f1:
                while k <= skipStreams:
                    rawData = np.fromfile(f1,dtype=np.int16,
                                        count=factor*2*SMP_STREAM)
                    k += 1

                while MEAS_RUNNING:
                    if NBUF < 1:
                        rawData = np.fromfile(f1, dtype=np.int16,
                                            count=factor*2*SMP_STREAM)

                        if len(rawData)==factor*2*SMP_STREAM:
                            if factor==1:
                                samples = (rawData[0::2].astype(np.float32)
                                    + 1j * rawData[1::2].astype(np.float32))
                            else:
                                if FIR_FILTER:
                                    samples = (rawData[0::2].astype(np.float32)
                                       + 1j * rawData[1::2].astype(np.float32))
                                    samples = dec.process(samples)
                                else:
                                    samples = (rawData[0::4].astype(np.float32)
                                       + 1j * rawData[1::4].astype(np.float32))
                            pushToBuffer(samples/1000)
                        else:
                            MEAS_RUNNING = False
                            statusMsg = 'EOF'

                        if (loop.time()>end_time):
                            statusMsg = 'Timeout'
                            MEAS_RUNNING = False

                    await asyncio.sleep(ASYNCIO_SLEEP_TIME)

    except BaseException as err:
        printException()
        statusMsg = err
    finally:
        MEAS_RUNNING = False
        print(statusMsg)


# -------- JSON Encoder for numpy --------------------------------------------

class MyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(MyEncoder, self).default(obj)


# ----------- Save Results ---------------------------------------------------

def saveResults(path):
    saveDate = datetime.now().strftime("%d%m%y_%H%M")
    try:
        with open(f'{path}{SMP_CODE}_{NO_CODES}_'\
                  f'{saveDate}.pickle','wb') as file:
            pickle.dump(RESULT_LIST,file)

    except BaseException as err:
        print('Fehler: ',err)


# ------- Find maximum in correlation (code phase) ---------------------------

def findCodePhase(gpsCorr):
    mean = np.mean(gpsCorr)
    std = np.std(gpsCorr)
    delay = -1

    mx = np.argmax(gpsCorr)
    normMaxCorr = (gpsCorr[mx]-mean)/std
    if normMaxCorr > CORR_MIN:
        delay = mx

    return delay,normMaxCorr


# ------  demodulate doppler frequency, used for sweepFrequency --------------

def demodDoppler(data,dopplerFreq,dopplerPhase,N):
    factor = np.exp(-1j*(dopplerPhase+2*np.pi*dopplerFreq*SEC_TIME[:N]))
    dopplerPhase += 2*np.pi*dopplerFreq*SEC_TIME[N-1]
    return factor*data[:N], np.remainder(dopplerPhase,2*np.pi)


# -------- sweep frequency ---------------------------------------------------


def sweepAllSats(data,freq,satLst,satFound,itSweep=2):
    sweepReady = False
    avg = min(SWEEP_CORR_AVG,NO_CODES)
    N = avg*SMP_CODE

    phase = 0
    it = 0
    dt = 0
    t0 = time.perf_counter()
    while freq < MAX_FREQ and (it < itSweep and dt < SWEEP_ALL_DT):
        newData,_ = demodDoppler(data,freq,phase,N)
        df = 0
        for i in range(avg):
            dfm = fft(newData[i*SMP_CODE:(i+1)*SMP_CODE])
            df += dfm
        fftData = df/avg

        removeLst = []
        for satNo in satLst:
            corr = np.abs(ifft(fftData*np.conjugate(FFT_CACODE[satNo])))
            delay,normMaxCorr = findCodePhase(corr)
            if delay > -1:
                satFound.append((normMaxCorr,satNo,freq,delay))
                removeLst.append(satNo)

        for satNo in removeLst:
            satLst.remove(satNo)

        freq += STEP_FREQ
        if (freq >= MAX_FREQ):
            sweepReady = True
            freq -= MAX_FREQ - MIN_FREQ

        it += 1
        dt = (time.perf_counter() - t0)*1000      # in ms

    return sweepReady,freq,sorted(satFound,reverse=True)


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


def reportFoundSats(foundSats,sweepDT):
    sumDT = np.sum(sweepDT)*1000
    maxDT = np.max(sweepDT)*1000
    noCalls = len(sweepDT)
    print(f'Found Satellites ({sumDT:1.1f} ms in {noCalls} calls, '\
          f'max {maxDT:1.1f} ms):')
    for fs in foundSats:
        print(f'PRN {fs[1]:02d} Corr:{fs[0]:4.1f}  f={fs[2]:+7.1f}')
    print()


# ------- Multiprocessing functions ------------------------------------------

def runProc(inQ,outQ):
    while True:
        msg = inQ.get()

        if msg[0]=='initPool':
            global WORKER_NO

            WORKER_NO = msg[1]
            process = mp.current_process()
            name = process.name
            outQ.put((name,WORKER_NO))

        elif msg[0]=='initInst':
            global SATPROC

            satNo,freq,delay,measParam = msg[1]
            updateGlobals(measParam)
            SATPROC = gpslib.SatStream(satNo,NO_CODES,SMP_CODE,
                                       freq,delay=delay,
                                       itSweep=SWEEP_IT,
                                       corrMin=CORR_MIN,
                                       corrAvg=CORR_AVG,
                                       sweepCorrAvg=SWEEP_CORR_AVG)
            outQ.put(satNo)

        elif msg[0]=='delInst':
            done = False
            if 'SATPROC' in globals():
                del SATPROC
                done = True
            outQ.put(done)

        elif msg[0]=='runInst':
            data,smpTime = msg[1]
            swFq,frameData,coPh,cpQ = SATPROC.process(data,smpTime)
            satNo = SATPROC.SAT_NO
            outQ.put((swFq,satNo,frameData,coPh,cpQ))

        elif msg[0]=='done':
            break


def initMultiProcPool(poolNo):
    pool = []
    for workerNo in range(poolNo):
        inQ = mp.Queue()
        outQ = mp.Queue()
        satProc=mp.Process(target=runProc, args=(inQ,outQ,),
                           daemon=True,name='worker%d' % (workerNo,))
        satProc.start()
        pool.append((inQ,outQ,satProc))

    pnoLst = []
    for workerNo,(inQ,_,_) in enumerate(pool):
        inQ.put(('initPool',workerNo))

    res = []
    for _,outQ,_ in pool:
        name,no = outQ.get()

    poolWorker = [0]*poolNo         # 0 = available;
                                    # X = occupied with PRN X
    return pool,poolNo,poolWorker


def closeMultiProcPool(pool):
    for inQ,outQ,satProc in pool:
        inQ.put(('done',None))
        satProc.join()
        satProc.close()


def delPoolStreams(pool,poolNo,poolWorker,actSatSet,delSatSet):

    for satNo in delSatSet:
        wno = poolWorker.index(satNo)
        inQ,outQ,_ = pool[wno]
        inQ.put(('delInst',None))
        done = outQ.get()
        if done:
            poolWorker[wno] = 0     # 0 = available;
                                    # X = occupied with PRN X
    actSatSet = actSatSet - delSatSet

    return poolWorker,actSatSet


def initPoolStreams(pool,poolNo,poolWorker,
                    actSatSet,newSatSet,foundSats,measParam):

    if len(newSatSet) > 0:
        for wno,sno in enumerate(poolWorker):
            if sno == 0:
                newSat = newSatSet.pop()
                poolWorker[wno] = newSat
                inQ,outQ,_ = pool[wno]
                _,_,freq,delay = list(filter(lambda e:e[1]==newSat,
                                             foundSats))[0]
                inQ.put(('initInst',(newSat,freq,delay,measParam)))
                newSat = outQ.get()
                actSatSet.add(newSat)
                if len(newSatSet) == 0:
                    break

    return poolWorker,actSatSet


def satCalc(actSatSet,pool,poolWorker,data,smpTime):
    outQLst=[]
    for sno in actSatSet:
        wno = poolWorker.index(sno)
        inQ,outQ,_ = pool[wno]
        inQ.put(('runInst',(data,smpTime)))
        outQLst.append(outQ)

    resLst=[]
    for outQ in outQLst:
        res = outQ.get()
        resLst.append(res)

    return resLst


# ------ select satellites ---------------------------------------------------


def getNewSats(actSatSet,illSatSet,foundSats,cpQLst):
    # select currently active sats with sufficient correlation signal
    goodSatSet = set()
    for satNo in cpQLst:
        cpQ,cpL = cpQLst[satNo]
        if (cpQ > 0 or cpL > 0):
            goodSatSet.add(satNo)
    goodSatSet -= illSatSet
    # remove these from foundSats and select max number of new sats with
    # largest correlation signal
    fs = list(filter(lambda it: it[1] not in goodSatSet|illSatSet,foundSats))
    maxfs = MAX_SAT - len(goodSatSet)
    foundSatSet = goodSatSet | {item[1] for item in fs[:maxfs]}

    commonSats = actSatSet & foundSatSet   # intersection
    delSatSet = actSatSet - commonSats     # to be deleted
    newSatSet = foundSatSet - commonSats   # to be initialized

    return delSatSet,newSatSet


# ------- main - process data  -----------------------------------------------

async def processData(sockUDP,measParam):
    global MEAS_RUNNING
    global SMP_TIME
    global RESULT_LIST
    global CLOSE_RECV

    sweepAllFreq = True
    dopplerFreq = MIN_FREQ

    pool,poolNo,poolWorker = initMultiProcPool(MAX_SAT)
    actSatSet = set()
    illSatSet = {sat for sat in EXCLUDE_SAT}

    coPhLst,cpQLst = {},{}
    skippedData = 0
    satLst = SAT_ALL.copy()
    foundSats = []
    msg = ''
    sweepDT = []

    try:
        while MEAS_RUNNING:

            if NBUF >= 1:
                data,skip = pullFromBuffer()
                skippedData += skip*SMP_STREAM       # for report
                SMP_TIME += (1 + skip)*SMP_STREAM    # timestamp for data[0]

                if sweepAllFreq:
                    t0 = time.perf_counter()
                    sweepReady,dopplerFreq,foundSats \
                        = sweepAllSats(data,dopplerFreq,satLst,
                                       foundSats,itSweep=SWEEP_ALL_IT)
                    sweepDT.append(time.perf_counter() - t0)

                    if sweepReady:
                        sweepAllFreq = False
                        # sorted list of (corrMax,satNo,freq,delay)
                        reportFoundSats(foundSats,sweepDT)
                        delSatSet,newSatSet \
                            = getNewSats(actSatSet,illSatSet,foundSats,cpQLst)
                        if len(delSatSet) > 0:
                            poolWorker,actSatSet \
                                = delPoolStreams(pool,poolNo,poolWorker,
                                                 actSatSet,delSatSet)
                        poolWorker,actSatSet \
                            = initPoolStreams(pool,poolNo,poolWorker,actSatSet,
                                              newSatSet,foundSats,measParam)

                else:
                    # start multiprocessing
                    resLst = satCalc(actSatSet,pool,poolWorker,data,SMP_TIME)

                    frameLst = []
                    streamNo = SMP_TIME//SMP_STREAM
                    for swFq,satNo,fLst,coPh,cpQ in resLst:
                        frameLst += fLst
                        cpQLst[satNo] = cpQ
                        if coPh >= 0:
                            if satNo in coPhLst:
                                coPhLst[satNo].append((streamNo,coPh))
                            else:
                                coPhLst[satNo] = [(streamNo,coPh)]
                        for dct in fLst:
                            if 'satHealth' in dct and dct['satHealth']!=0:
                                illSatSet.add(satNo)

                    # all frames once per sec (also from sweeps);
                    # cpPh every cycle (NO_CODES ms)
                    if len(frameLst)>0:
                        res = pickle.dumps((skippedData,frameLst,coPhLst))
                        if SAVE_PICKLE:
                            RESULT_LIST.append(res)
                        if SEND_OVER_UDP:
                            try:
                                sockUDP.sendto(res, (UDP_IP, UDP_PORT))
                            except socket.error:
                                printException()
                        coPhLst = {}
                        skippedData = 0

                try:
                    msg,addr = sockUDP.recvfrom(UDP_BUFSIZE_2)
                except ConnectionResetError:
                    pass
                except socket.error as err:
                    if err.args[0] != errno.EWOULDBLOCK:
                        raise

                if (msg == b'SWEEP'):
                    msg = ''
                    sweepDT = []
                    sweepAllFreq = True
                    satLst = SAT_ALL.copy()
                    foundSats = []

                elif (msg==b'STOP'):
                    msg = ''
                    MEAS_RUNNING = False

                elif (msg==b'CLOSE'):
                    msg = ''
                    MEAS_RUNNING = False
                    CLOSE_RECV = True

            await asyncio.sleep(ASYNCIO_SLEEP_TIME)

    except BaseException as err:
        printException()
    finally:
        MEAS_RUNNING = False
        if SAVE_PICKLE:
            saveResults(DATA_PATH)
        closeMultiProcPool(pool)
        print('Pool closed')


# --------------- Main -------------------------------------------------------

async def main():
    global CLOSE_RECV,NO_CODES

    if NO_CODES not in NO_CODES_LST:
        raise ValueError("Value of NO_CODES is not available")

    sockUDP = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sockUDP.bind(('', UDP_PORT_2))         # accept all
    sockUDP.setblocking(0)                 # no blocking

    msg = ''
    startMeas = False

    if SEND_OVER_UDP:
        print('\nWaiting for start signal from IP %s\n'%(UDP_IP))
    elif not SAVE_PICKLE:
        print('\nNothing to do ...')
        return

    try:
        while not CLOSE_RECV:

            if not SEND_OVER_UDP:
                # run only once (e.g. PICKLE=True)
                measParam = {}
                startMeas = True
                CLOSE_RECV = True

            else:
                # dummy message to send IP address to gpseval
                sockUDP.sendto(b'addr', (UDP_IP, UDP_PORT))
                time.sleep(UDP_SLEEP_TIME)   # wait for gpseval

                try:
                    msg,addr = sockUDP.recvfrom(UDP_BUFSIZE_2)
                except ConnectionResetError:
                    pass
                except socket.error as err:
                    if err.args[0] != errno.EWOULDBLOCK:
                        raise
                
                if isinstance (msg,bytes):
                    if msg[:5] == b'START':
                        measParam = pickle.loads(msg[5:])
                        msg = ''
                        updateGlobals(measParam)
                        print('NO_CODES = %d'%measParam['NO_CODES'])
                        startMeas = True

                    elif (msg==b'CLOSE'):
                          msg = ''
                          CLOSE_RECV = True

            if startMeas:
                startMeas = False
                setStartConditions()
                startTime = time.time()
                loop = asyncio.get_event_loop()
                task2 = loop.create_task(processData(sockUDP,measParam))

                if LIVE_MEAS:
                    task1 = loop.create_task(streamLive())
                else:
                    task1 = loop.create_task(streamData(BIN_PATH,BIN_DATA))

                await task2
                print('Task2 finished')

                await asyncio.wait_for(task1,1)
                print('Task1 finished')
                print(time.time()-startTime)
                sockUDP.sendto(b'done', (UDP_IP, UDP_PORT))                

                if not CLOSE_RECV:
                    print('\nWaiting for start signal from IP %s\n'%(UDP_IP))

    finally:
        sockUDP.close()
        print('udp socket closed')


# -------- start here --------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("-ip", type=str, help="IP address of gpseval.py")

    args = parser.parse_args()

    if args.ip is not None:
        UDP_IP = args.ip

    mp.set_start_method('spawn')   # default in POSIX is 'fork'

    FFT_CACODE = calcCacodesFFT(SMP_CODE) # for sweep-all in multiprocessing

    asyncio.run(main())
