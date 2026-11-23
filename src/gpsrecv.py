# SPDX-FileCopyrightText: Copyright (C) 2023 Andreas Naber <annappo@web.de>
# SPDX-License-Identifier: GPL-3.0-only

from gpsglob import (
    RECEIVER,RTL_SDR,AIRSPY,NO_CODES,LIVE_MEAS,MEAS_TIME,SKIP_DATA,
    MAX_SAT,EXCLUDE_SAT,SAVE_PICKLE,SEND_OVER_UDP,BIN_DATA,RTL_FREQ_CORR,
    CORR_AVG,CORR_MIN,SWEEP_CORR_AVG,IP_EVAL,PORT_EVAL,UDP_BUF_MSG,
    PORT_MIN,PORT_MAX,SMP_RATE,SMP_CODE,SMP_STREAM,DATA_PATH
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
import ipaddress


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

# --- Airspy -----------------------------------------------------------------

RF_BIAS    =  1            # bias-tee, 0 .. 1
BIT_PACK   =  1            # bit packing 3 * 12 bit --> 2 * 16 bit
NO_BIT_PACK = 0            # no bit packing
LNA_GAIN   = 14            # default 14;  tuner gain, 0 .. 15 (1. stage)
MIXER_GAIN = 12            # default 12; mixer gain, 0 .. 15 (2. stage)
VGA_GAIN   = 13            # default 13; general gain 0.. 15 (before ADC)

# --- variables for data buffer ----------------------------------------------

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

# ----------- Streaming real-time data ---------------------------------------

async def streamLive():
    global MEAS_RUNNING

    measTime = MEAS_TIME if MEAS_TIME > 0 else 1E6

    if RECEIVER == RTL_SDR:
    
        try:
            sdr = RtlSdr()
            sdr.set_bias_tee(True)
            sdr.sample_rate = SMP_RATE
            if RTL_FREQ_CORR != 0:
                sdr.freq_correction = RTL_FREQ_CORR
            sdr.center_freq = GPS_FREQ_L1
            sdr.gain = SDR_GAIN
            sdr.bandwidth = SDR_BANDWIDTH
        except Exception as e:
            print(e)
            MEAS_RUNNING = False
            return
            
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

    if RECEIVER == AIRSPY:
    
        try:
            sdr = dev.Airspy()
            bitPacking = BIT_PACK if SMP_CODE > 6000 else NO_BIT_PACK
            sdr.set_packing(bitPacking)
            sdr.set_rf_bias(RF_BIAS)
            sdr.set_sample_type(dev.AIRSPY_SAMPLE_FLOAT32_IQ)
            sdr.set_samplerate(SMP_RATE)
            sdr.set_frequency(GPS_FREQ_L1)
            sdr.set_lna_gain(LNA_GAIN)
            sdr.set_mixer_gain(MIXER_GAIN)
            sdr.set_vga_gain(VGA_GAIN)
        except Exception as e:
            print(e)
            MEAS_RUNNING = False
            return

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
                samples = sdr.get_samples(SMP_STREAM)
                if samples is not None:
                    if sno>skipStreams:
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

        if RECEIVER==AIRSPY:
            with open(path+dataFile,'rb') as f1:
                while k <= skipStreams:
                    rawData = np.fromfile(f1,dtype=np.int16,
                                        count=2*SMP_STREAM)
                    k += 1

                while MEAS_RUNNING:
                    if NBUF < 1:
                        rawData = np.fromfile(f1, dtype=np.int16,
                                            count=2*SMP_STREAM)

                        if len(rawData)==2*SMP_STREAM:
                            samples = (rawData[0::2].astype(np.float32)
                                + 1j * rawData[1::2].astype(np.float32))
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


def sweepAllSats(data,freq,satLst,satFound):
    sweepReady = False
    avg = min(SWEEP_CORR_AVG,NO_CODES)
    N = avg*SMP_CODE

    phase = 0
    dt = 0
    t0 = time.perf_counter()
    while freq < MAX_FREQ and dt < SWEEP_ALL_DT:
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

        dt = abs(time.perf_counter() - t0)*1000      # in ms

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
                        = sweepAllSats(data,dopplerFreq,satLst,foundSats)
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
                                sockUDP.sendto(res, (IP_EVAL, PORT_EVAL))
                            except socket.error:
                                printException()
                        coPhLst = {}
                        skippedData = 0

                try:
                    msg,addr = sockUDP.recvfrom(UDP_BUF_MSG)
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
        print('gpsrecv: pool closed')


# --------------- Main -------------------------------------------------------

async def main():
    global CLOSE_RECV,NO_CODES

    if NO_CODES not in NO_CODES_LST:
        raise ValueError("Value for NO_CODES is not available")

    sockUDP = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sockUDP.setblocking(0)                 # no blocking

    msg = ''
    startMeas = False

    if SEND_OVER_UDP:
        print('\ngpsrecv: waiting for start signal from IP %s\n'%(IP_EVAL))
    elif not SAVE_PICKLE:
        print('\ngpsrecv: nothing to do ...')
        return

    try:
        while not CLOSE_RECV:

            if not SEND_OVER_UDP:
                # run only once (e.g. PICKLE=True)
                measParam = {}
                startMeas = True
                CLOSE_RECV = True

            else:
                # dummy message to send address to gpseval
                sockUDP.sendto(b'addr', (IP_EVAL, PORT_EVAL))
                time.sleep(UDP_SLEEP_TIME)   # wait for gpseval

                try:
                    msg,addr = sockUDP.recvfrom(UDP_BUF_MSG)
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
                        startMeas = True

                    elif (msg==b'CLOSE'):
                          msg = ''
                          CLOSE_RECV = True

            if startMeas:
                startMeas = False
                setStartConditions()
                startTime = time.time()
                print('Started at %s' % time.strftime('%H:%M:%S',time.localtime())) 
                loop = asyncio.get_event_loop()
                task2 = loop.create_task(processData(sockUDP,measParam))

                if LIVE_MEAS:
                    task1 = loop.create_task(streamLive())
                else:
                    task1 = loop.create_task(streamData(BIN_PATH,BIN_DATA))

                await task2
                print('gpsrecv: task2 finished')

                await asyncio.wait_for(task1,1)
                print('gpsrecv: task1 finished')
                print('gpsrecv: %1.2f s' %(time.time()-startTime))
                sockUDP.sendto(b'done', (IP_EVAL, PORT_EVAL))                

                if not CLOSE_RECV:
                    print('\ngpsrecv: waiting for start signal '+
                          'from IP %s\n'%(IP_EVAL))

    except BaseException:
        printException()
    finally:
        sockUDP.close()
        print('gpsrecv: udp socket closed')


# -------- start here --------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--ip",type=str,
                        help="IP address of gpseval.py")
    parser.add_argument("--port", type=int,
                        help="UDP port number of gpseval.py")

    args = parser.parse_args()

    try:
        if args.ip is not None:
            ipaddress.ip_address(args.ip)
            IP_EVAL = args.ip

        if args.port is not None:
            if args.port<PORT_MIN or args.port>PORT_MAX:
                raise ValueError(f"PORT must be in range {PORT_MIN} " +
                                 f"to {PORT_MAX}\n")
            PORT_EVAL = args.port

    except Exception as e:
        print('error:',e)
        exit(1)

    mp.set_start_method('spawn')   # default in POSIX is 'fork'

    FFT_CACODE = calcCacodesFFT(SMP_CODE) # for sweep-all in multiprocessing

    asyncio.run(main())
