# SPDX-FileCopyrightText: Copyright (C) 2023 Andreas Naber <annappo@web.de>
# SPDX-License-Identifier: GPL-3.0-only

from gpsglob import *
import matplotlib as mpl
mpl.use('qtagg')
import matplotlib.pyplot as plt
plt.ion()
import numpy as np
import datetime
import gpslib
import gpsui
import json
import socket
import errno
import pickle
import gpxpy
import time
import argparse


# ======== global variables ===================================================
# Only variables in gpsglob.py are intended for customization.

MY_FLOAT = np.float32
MY_COMPLEX = np.complex64

MEAS_RUNNING = True          # if False, all processes are stopped

EPHEM_FILE = 'ephem.json'    # filename of saved ephemerides
BIN_PATH = DATA_PATH         # path to IQ and pickle data
PATH_IS_REL = True           # if True add filename to DATA_PATH in GUI


# --- global lists and dictionairies ------------------------------------------

# SMP_STREAM is not an independent parameter (NO_CODES*SMP_CODE)
PARAM_NAMES = (
    'LIVE_MEAS','EVAL_PICKLE','BIN_DATA',
    'RECEIVER','SMP_RATE','NO_CODES','SMP_CODE','RTL_FREQ_CORR',
    'MEAS_TIME','SKIP_DATA',
    'SWEEP_INTERVAL','MIN_SAT','MAX_SAT','EXCLUDE_SAT',
    'CONF_HEIGHT','HEIGHT','HEIGHT_DEV',
    'CORR_AVG','CORR_MIN','SWEEP_CORR_AVG',
    'LOAD_EPHEM','POS_AVG_IN_SEC','MIN_OUT_DIST','MAX_SPEED',
    'SAVE_TRACK','SAVE_EVAL_RES','SAVE_PICKLE','SAVE_EPHEM',
    'OBS_AREA','SEND_OVER_UDP',
    'DATA_PATH','BIN_PATH','PATH_IS_REL'
)

def getGlobalParams():
    params = {}
    for name in PARAM_NAMES:
        params[name] = globals()[name]

    return params


def setGlobalParams(params):
    for name in params:
        globals()[name] = params[name]


def clearAllData():
    global ORB_LIST,FRAME_LIST,COPH_LIST,SAT_LOG,SAT_RES,SATRES_LIST,\
        POS_LIST,OUTLIER_LIST,FAIL_LIST,EPHEMERIDES,SAT_ILL

    ORB_LIST = {}            # save instances of SatOrb()
    FRAME_LIST = []          # list of subframes
    COPH_LIST = {}           # original code phases from measurement
    SAT_LOG = {}             # log errors and applied corrections
    SAT_RES = {}             # range estimates for satellites;
                             # list of (tow,streamNo,rangeEst,measDelay)
    SATRES_LIST = []         # list of positions from satellites; tuples contain
                             # (sat_No,tow,x,y,z,st+d_st,weekNum,dtms,cophStd)
    SAT_ILL = set()          # set of unhealthy satellites (from ephemerides)
    POS_LIST = []            # list of calculated ECEF positions (with outliers)
    OUTLIER_LIST = []        # list of outliers not used for positioning
    FAIL_LIST = []           # errors in fixing position;
                             # list of (tow,streamNo,cause);
                             # cause is either 'MAX_RESIDUAL' or 'EXCEPTION'
    EPHEMERIDES = {}         # orbit parameter of satellites

clearAllData()

# --- least-squares-fit -------------------------------------------------------

LSF_MAX_IT = 15          # max number of iteration for LSF
MAX_RESIDUAL = 1.0E-07   # max deviation for LSF
LSF_WEIGHT = True        # use weight function in LSF

# -------- JSON Encoder for numpy ---------------------------------------------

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


# ------ Save and load ephemerides of satellites ------------------------------

def copyEphems(ephem):
    global ORB_LIST

    for satNo in ORB_LIST:
        satOrbit = ORB_LIST[satNo]
        if satOrbit.data.ephemOk:
            ephem[satNo] = satOrbit.data.ephemData

    return ephem


def saveEphemerides(path,ephemfile,gpsTime):
    if gpsTime is None:
        return
 
    ephem = {}
    
    # time of evaluation
    date = datetime.datetime.now(datetime.UTC)
    ephem['UTC-Time'] = date.strftime('%Y-%m-%d %H:%M:%S UTC')
    date_utc = date.replace(tzinfo=datetime.timezone.utc)
    ephem['POSIX-Time'] = int(date_utc.timestamp())
    
    # time of measurement
    ephem['GPS-Time'] = gpsTime.strftime('%Y-%m-%d %H:%M:%S UTC')
    gps_utc = gpsTime.replace(tzinfo=datetime.timezone.utc)
    ephem['GPS-POSIX'] = int(gps_utc.timestamp())
    
    ephem = copyEphems(ephem)
    try:
        with open(path+ephemfile,'w') as file:
            json.dump(ephem,file,indent=2,cls=MyEncoder)
    except:
        printException()


def loadEphemerides(path,ephemfile,liveMeas):
    ephem = {}
    evalTime = 0
    gpsTime = 0
    currentTime = datetime.datetime.now(datetime.UTC)
    ct_UTC = currentTime.replace(tzinfo=datetime.timezone.utc)

    try:
        with open(path+ephemfile,'r') as file:
            ephDict = json.load(file)

        for key in ephDict:
            if key == 'GPS-POSIX':
                gpsTime = ephDict[key]
            elif key == 'GPS-Time':
                pass
            elif key == 'POSIX-Time':
                evalTime = ephDict[key]
            elif key == 'UTC-Time':
                pass
            else:
                # keys are saved as strings in JSON
                ephem[int(key)] = ephDict[key]

        # Ephemeris is typically valid for ~2 h
        if liveMeas:
            timeDist = ct_UTC.timestamp()-gpsTime
        else:
            timeDist = ct_UTC.timestamp()-evalTime

        if timeDist > 2*3600:
            ephem = {}

    except FileNotFoundError:
        pass
    except:
        printException()
        ephem = {}

    return ephem


# ----------- Load measured data from file ------------------------------

def loadMeasData(path,datafile):
    try:
        with open(path+datafile,'rb') as file:
            measData = pickle.load(file)
    except:
        measData = None
        print('Error: pickle file is not valid\n')

    return measData


# ----------- Load and save global settings ------------------------------

def saveParameters(path,params):
    try:
        with open(f'{path}params.json','w') as file:
            json.dump(params,file,indent=2,cls=MyEncoder)
    except:
        printException()


def loadParameters(path):
    try:
        with open(f'{path}params.json','r') as file:
            params = json.load(file)
            
    except FileNotFoundError:
        params = getGlobalParams()
    except:
        printException()
        params = getGlobalParams()

    return params


# ----------- Save Positions, Frames and CodePhases --------------------------

def saveResults(locTrack,meanSecTrack,path,params):
    now = datetime.datetime.now()
    saveDate = now.strftime("%y%m%d_%H%M")
    header = {'DATE':now.strftime("%Y-%m-%d"),'TIME':now.strftime("%H:%M")}
    header = header | params

    try:
        with open(f'{path}{saveDate}_Subframes.json','w') as file:
            json.dump(header,file,indent=2,cls=MyEncoder)
            json.dump(FRAME_LIST,file,indent=2,cls=MyEncoder)

        with open(f'{path}{saveDate}_SatRes.json','w') as file:
            json.dump(header,file,indent=2,cls=MyEncoder)
            json.dump(SATRES_LIST,file,indent=2,cls=MyEncoder)

        with open(f'{path}{saveDate}_ECEFPos.json','w') as file:
            json.dump(header,file,indent=2,cls=MyEncoder)
            json.dump(POS_LIST,file,indent=2,cls=MyEncoder)

        with open(f'{path}{saveDate}_CodePhases.json','w') as file:
            json.dump(header,file,indent=2,cls=MyEncoder)
            json.dump(COPH_LIST,file,indent=2,cls=MyEncoder)

        with open(f'{path}{saveDate}_Outlier.json','w') as file:
            json.dump(header,file,indent=2,cls=MyEncoder)
            json.dump(OUTLIER_LIST,file,indent=2,cls=MyEncoder)

        with open(f'{path}{saveDate}_AllPos.json','w') as file:
            json.dump(header,file,indent=2,cls=MyEncoder)
            json.dump(locTrack,file,indent=2,cls=MyEncoder)

        with open(f'{path}{saveDate}_MeanPos.json','w') as file:
            json.dump(header,file,indent=2,cls=MyEncoder)
            json.dump(meanSecTrack,file,indent=2,cls=MyEncoder)
    except:
        printException()


def saveGeoTrack(geoTrack,path):
    saveDate = datetime.datetime.now().strftime("%d%m%y_%H%M")
    gpx = gpxpy.gpx.GPX()
    gpx_track = gpxpy.gpx.GPXTrack()
    gpx.tracks.append(gpx_track)
    gpx_segment = gpxpy.gpx.GPXTrackSegment()
    gpx_track.segments.append(gpx_segment)

    for lon,lat,elev in geoTrack:
        gpx_segment.points.append(gpxpy.gpx.GPXTrackPoint(
                                  lon,lat, elevation=elev))
    try:
        with open(f'{path}{saveDate}.gpx','w') as file:
            file.write(gpx.to_xml())

    except:
        printException()


# ------- Exception handling  -------------------------------------------------

import linecache
import sys

EXC = ''

def printException():
    global EXC
    exc_type, exc_obj, tb = sys.exc_info()
    f = tb.tb_frame
    lineno = tb.tb_lineno
    filename = f.f_code.co_filename
    linecache.checkcache(filename)
    line = linecache.getline(filename, lineno, f.f_globals)
    EXC = ('EXCEPTION IN ({}, LINE {} "{}"): {}'\
           .format(filename, lineno, line.strip(), exc_obj))
    print(EXC)


# ------- exclude sats -------------------------------------------------------

def exclSats(frameLst,cpLst,satLst):

    frameLst = [sf for sf in frameLst if sf['SAT'] not in satLst]

    for sat in satLst:
        cpLst.pop(sat,None)

    return frameLst,cpLst


# ------- evaluate -----------------------------------------------------------

def getSatOrbit(satNo):
    global ORB_LIST
    global EPHEMERIDES
    global SAT_LOG

    if satNo in ORB_LIST:
        satOrbit = ORB_LIST[satNo]
    else:
        SAT_LOG[satNo] = ['LOG for Sat %d' % (satNo)]
        ephem = EPHEMERIDES[satNo] if satNo in EPHEMERIDES else None
        satOrbit = gpslib.SatOrbit(satNo,NO_CODES,SMP_CODE,eph=ephem)
        ORB_LIST[satNo] = satOrbit

    return satOrbit


def evalData(frameLst,cpLst,errLst,swpLst):
    satResLst = []
    satPosLst = []
    gpsTime = None
    # A frame list is generated once per second and then contains a subframe
    # for each sat. For sweeps frameLst is generated every NO_CODES millisec
    # and does NOT contain all sats.
    for sf in frameLst:
        satNo = sf['SAT']
        satOrbit = getSatOrbit(satNo)
        if (satOrbit.status==satOrbit.healthErr) or (satNo in SAT_ILL):
            sf['EPH'] = 'ill'
            SAT_ILL.add(satNo)
        elif satOrbit.data.ephemOk:
            sf['EPH'] = 'Ok'
        else:
            sf['EPH'] = ''
        if 'SWP' in sf and sf['SWP']:
            swpLst[satNo] = 'sweep'

        if 'ID' in sf:
            satOrbit.readFrame(sf)

    actSats = set()
    # the currently active sats in cpLst and frameLst are not identical
    for satNo in cpLst:
        satOrbit = getSatOrbit(satNo)
        status = satOrbit.status

        if status > satOrbit.notReady:
            errLst[satNo] = satOrbit.errmsg

        res = satOrbit.evalCodePhase(cpLst[satNo],relCorr=True)
        # list of tuples (sat_No,tow,x,y,z,st+d_st,weekNum,dtms,cophStd)
        if len(res) > 0:
            satResLst += res
            actSats.add(satNo)
            _,tow,x,y,z,_,weekNum,dtms,_ = res[0]
            satPosLst += [[tow,satNo,(x,y,z)]]
            if gpsTime is None:
                gpsTime = gpslib.gpsTime(tow,weekNum) \
                          + datetime.timedelta(seconds=dtms/1000)

    return satPosLst,satResLst,errLst,swpLst,actSats,gpsTime


def ecefPositions(satResLst,ecefPosStat,ecefViewPos):
# ----- Input ----------------------------------------
# satResLst is list of
#   sat_No : PRN of satellite
#   tow    : time of week as time reference (preamble)
#   x,y,z  : satellite position (ECEF)
#   st+d_st: corrected sample time (local time)
#   weekNum: week number
#   dtms  : time lag to tow; dtms in ms
#   cophStd: standard deviation of code phase
# ----- Output ----------------------------------------
# SAT_RES[satNo] is list of
#   tow    : time of week
#   dtms   : time lag to tow in ms
#   range  : distance satellite to receiver
#   delay  : measured propagation time of signal (in m)
# recPosList is list of
#   gpsTime: time of measurement
#   x,y,z  : recorder position (ECEF)
# ------------------------------------------------------
    minSat = 3 if CONF_HEIGHT else 4
    calcSat = max(MIN_SAT,minSat)
    recPosLst,lsfFailLst = [],[]
    locStart = [0,0,0,0]
    if ecefPosStat is None:
        locStart[1:] = ecefViewPos            # approx. location
    else:
        locStart[1:] = ecefPosStat[0]         # previous fix

    # sort result list in order tow, dtms, satNo
    satResLst.sort(key = lambda e: (e[1],e[7],e[0]))
    r = 0
    while r < len(satResLst):
        # filter entries with equal (tow,dtms)
        bLst=[satResLst[r]]
        tow,dtms = satResLst[r][1],satResLst[r][7]
        r += 1
        while r < len(satResLst) and \
        (satResLst[r][1],satResLst[r][7]) == (tow,dtms):
            bLst.append(satResLst[r])
            r += 1
        nSat = len(bLst)
        if nSat >= calcSat:
            # with a sufficient number of sats fix the receiver position
            satCoord = np.zeros((3,nSat))
            timeDel = np.zeros(nSat)
            timeStd = np.zeros(nSat)
            for i in range(nSat):
                weeknum = bLst[i][6]           # weeknum
                satCoord[:,i]=bLst[i][2:5]     # (x,y,z)
                timeDel[i] = bLst[i][5]        # sample time
                timeStd[i] = bLst[i][8]        # cophStd
            stdDev = timeStd if LSF_WEIGHT else None
            try:
                # output recPosition is (t0,x,y,z)
                recPosition,residuals,rangeEst,measDelay \
                    = gpslib.leastSquaresPos(minSat,satCoord,timeDel,
                                             maxResidual=MAX_RESIDUAL,
                                             maxIt=LSF_MAX_IT,recPos=locStart,
                                             height=HEIGHT,hDev=HEIGHT_DEV,
                                             stdDev=stdDev)
            except:
                lsfFailLst.append((tow,dtms,'EXCEPTION'))
            else:
                if residuals[-1] <= MAX_RESIDUAL:
                   # fit was succesful; save in list SAT_RES
                    gpsTime = gpslib.gpsTime(tow,weeknum) \
                              + datetime.timedelta(seconds=dtms/1000)
                    gt_utc = gpsTime.replace(tzinfo=datetime.timezone.utc)
                    recPosition[0] = gt_utc.timestamp()  # POSIX-Time in sec
                    recPosLst.append(recPosition)
                    for i in range(nSat):
                        satNo = bLst[i][0]
                        if satNo not in SAT_RES:
                            SAT_RES[satNo] = []
                        SAT_RES[satNo].append((tow,dtms,rangeEst[i],
                                               measDelay[i]))
                else:
                    # accuracy of fit not sufficient; save in fail list
                    lsfFailLst.append((tow,dtms,'MAX_RESIDUAL'))

    return recPosLst,lsfFailLst


# ------- calc mean position with 1s period -----------------------------------

def meanSecPosition(recPosLst):
    r = np.asarray([item[1:] for item in recPosLst])
    meanSecPos = np.mean(r,axis=0)              # (xmean,ymean,zmean)

    return meanSecPos


# ------- statistics of positions (ECEF coordinates) --------------------------


def ecefStatistics(allStat,allPosLst,recPosLst,lastPosTime):
    global OUTLIER_LIST

    r = [item[1:] for item in recPosLst]        # max number is 1008/NO_CODES
    newPosTime = recPosLst[0][0]                # POSIX time in sec
    if lastPosTime is None:
        lastPosTime = newPosTime

    if allStat is not None:
        allMean = allStat[0]                    # previous average position
    else:
        allMean = np.mean(r,axis=0)             # (xmean,ymean,zmean)

    # include time gaps between fixes to identify outliers
    minOutDist = MIN_OUT_DIST + (newPosTime-lastPosTime) * MAX_SPEED
    # distance to mean value for each fixed position
    drLst = np.linalg.norm(np.asarray(r)-allMean,axis=1)
    # position is regarded as outlier if distance to mean > minOutDist
    outLst = [i for i,dr in enumerate(drLst) if dr > minOutDist]
    # remove outliers from result list
    for i in reversed(outLst):
        OUTLIER_LIST.append(recPosLst[i])
        del r[i]
        del recPosLst[i]

    # calculate mean position and standard deviation
    if r != []:
        allPosLst += recPosLst
        lastPosTime = recPosLst[-1][0]
        noPosAvg = POS_AVG_IN_SEC * (1008 // NO_CODES)  # max no for average
        if noPosAvg == 0:
            avgPos = [item[1:] for item in allPosLst]   # avg over all pos
        else:
            avgPos = [ap[1:] for ap in filter(lambda item:
                  lastPosTime-item[0]<=POS_AVG_IN_SEC,allPosLst[-noPosAvg:])]

        allMean = np.mean(avgPos,axis=0)
        allDev = np.std(avgPos,axis=0)
        allN = len(avgPos)
        allOut = len(OUTLIER_LIST)
        allStat = (allMean,allDev,allN,allOut)

    return allStat,allPosLst,recPosLst,lastPosTime


# ------- evaluate code phase -------------------------------------------------

# Overflow and phase error detection of code phases
# max code phase drift is 6.6/sec for SMP_CODE = 2048;
# typ. sd is 0.05-0.10 (RTL-SDR); drift over 32 ms < 6.6*32ms/1s = 0.206;
#
def cpOflCorrection(satNo,cplst,errStream):
    global SAT_LOG

    diffTol = SMP_CODE // 10     # tolerance for neighboured code phase values
                                 # (overflow detection)
    maxDiffNo = NO_CODES // 4    # allowed gap between stream numbers for code
                                 # phases of succeeding lists
    maxDrift = 6.6/2048*SMP_CODE*NO_CODES/1000
                                   # maximum drift between streams
    noiseOffset = 1/2048*SMP_CODE  # accounts for noise contribution

    cpl = cplst.copy()
    ovfl = 0
    pno,pcp = cpl[0]
    # first, correct overflow within stream
    for i in range(1,len(cpl)):
        no,cp = cpl[i]
        cp += ovfl*SMP_CODE
        diff = pcp - cp
        if np.isclose(abs(diff),SMP_CODE,rtol=1E-5,atol=diffTol):
            cp += np.sign(diff)*SMP_CODE
            ovfl += np.sign(diff)
        if abs(cp-pcp) > (noiseOffset+(no-pno-1)*maxDrift):
            if satNo in SAT_LOG:  # if not yet created (in getSatOrbit)
                SAT_LOG[satNo].append('%d [%d]: cpMaxDev(1) error:%1.2f - '\
                            'possible phase error' % (no,no-pno,abs(cp-pcp)))
            # phase error happens somewhere in the range (pno,no]
            for j in range(no-pno):
                errStream[no-j] = errStream[no-j]+1 if no-j in errStream else 1
        cpl[i] = (no,cp)
        pno,pcp = no,cp
    # now find phase errors in comparison to previous code phase list
    if len(cpl) > 0 and satNo in COPH_LIST and len(COPH_LIST[satNo]) > 0:
        no,cp = cpl[0]                       # first entry in new list
        pno,pcp = COPH_LIST[satNo][-1]       # last entry of previous list
        if no - pno <= maxDiffNo:
            diff = pcp - cp
            if np.isclose(abs(diff),SMP_CODE,rtol=1E-5,atol=diffTol):
                cp += np.sign(diff)*SMP_CODE
            if abs(cp-pcp) > (noiseOffset+(no-pno-1)*maxDrift):
                if satNo in SAT_LOG:
                    SAT_LOG[satNo].append('%d [%d]: cpMaxDev(2) error:%1.2f'\
                          ' - possible phase error' % (no,no-pno,abs(cp-pcp)))
                for j in range(no-pno):
                    errStream[no-j] \
                        = errStream[no-j]+1 if no-j in errStream else 1

    return cpl,errStream


# Rarely several datastreams get lost (e.g. overwritten in buffer) and as a
# result the time references are no longer valid. It is important to capture
# these errors before getting an endless bunch of failures when calculating
# receiver positions. A straightforward way to do that is to compare the code
# phases of all satellites and find correlated jumps in the curves. Therefore,
# phase error detection has to be done before the code phases are passed to
# SatOrbit() instances. In the case of small time gaps between succeeding code
# phases, phase error detection is quite simple (see cpOflCorrection). For
# larger gaps (between lists) error detection can be omitted, since a large
# gap for more than one satellite is rare and correlated errors of few
# satellites is sufficient (currently 3). Besides error detection, code phases
# must also be corrected regarding overflow (jumps from 0 to SMP_CODE-1 or
# from SMP_CODE-1 to 0). This is done here for overflow WITHIN a code phase
# list, so the first value in the list is always within [0,SMP_CODE-1]. The
# overflow correction BETWEEN lists is done later in SatOrbit(), because the
# offset for overflow correction is reset with a new time reference.
def prepCodePhase(coPhLst,noPhaseErr):
    global SAT_LOG

    minSatErr = 3
    minEntries = NO_CODES // 4
    cpl,errStream = {},{}
    for satNo in coPhLst:
        if len(coPhLst[satNo]) >= minEntries:
            cpl[satNo],errStream = cpOflCorrection(satNo,coPhLst[satNo],
                                                   errStream)
    if len(errStream) > 0 and max(errStream.values()) >= minSatErr:
        # at least three sats have an error at the same time
        keySNO = max(errStream, key=errStream.get)
        satErr = max(errStream.values())
        for satNo in SAT_LOG:
            if satNo in SAT_LOG:
                SAT_LOG[satNo].append('%d: phase error(%d) - new time ref'\
                                      % (keySNO,satErr))
            # notifies sats to discard all frames before stream keySNO
            cpl[satNo] = [(keySNO,None)]
        noPhaseErr += 1

    return cpl,noPhaseErr


# ------- main - process data  ------------------------------------------------

def processData(params):
    global MEAS_RUNNING,FRAME_LIST,SATRES_LIST,POS_LIST,COPH_LIST,FAIL_LIST,\
           OUTLIER_LIST,CONF_HEIGHT,HEIGHT,EPHEMERIDES,MEAS_DATA

    if params is None:
        params = loadParameters(DATA_PATH)
    # initalize user interface
    gpsUI = gpsui.GpsUI(params)
    resetAll = True
    recvAddr = None
    sockUDP = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Security: data is deserialized with pickle, which can execute
        # arbitrary code when given malicious input. Default is loopback
        # (127.0.0.1) only. Bind to a non-local address only in a trusted
        # network and restrict access to this UDP port by firewall.
        sockUDP.bind((IP_EVAL, PORT_EVAL))     # for receiving messages
    except:
        printException()
        plt.close()
        MEAS_RUNNING = False

    sockUDP.setblocking(0)
    evalStarted = False                        # triggered by start button

    try:
        while MEAS_RUNNING:

            if resetAll:
                dataIdx = 0                    # for pickle data
                swpTime,allSkipData,noPhaseErr,nof = 0,0,0,0
                geoSecTrack,geoPosTrack = [],[]
                gstStart = 0                   # first location to show on map
                resetAll,resetStats = False,True
                gpsTime = None

            if resetStats:
                ecefAllPos,OUTLIER_LIST,FAIL_LIST = [],[],[]
                errLst,swpLst = {},{}
                lastPosTime,ecefPosStat = None,None
                firstMeanPos,geoFirstPos = None,None
                allSkipData = 0
                meanSec = (0,0)
                locTrack,meanSecTrack = [(0,0)],[(0,0)]
                ecefViewPos = gpslib.geoToEcef(OBS_AREA[0],
                                               OBS_AREA[1],0)
                gpsUI.printMeanSecTrack(meanSecTrack)
                gpsUI.printTrack(locTrack)
                gstStart,gptStart = len(geoSecTrack),len(geoPosTrack)
                resetStats = False

            events,confHeight,txtHeight = gpsUI.getEvents()
            CONF_HEIGHT,HEIGHT = confHeight,int(txtHeight)
            trigStart,trigStop,trigClose,trigSweep,\
                trigShowMap,resetStats,zoom = events
            dataPck,loc = None,None

            try:
                if EVAL_PICKLE and evalStarted:
                    dataPck = MEAS_DATA[dataIdx]
                    dataIdx += 1
                else:
                    dataPck, addr = sockUDP.recvfrom(UDP_BUF_DATA)
                    recvAddr = addr
                    if dataPck == b'addr':
                        raise ValueError('got address')
                    elif dataPck == b'done':
                        trigStop = True
                        raise ValueError('job done')

            except IndexError:
                # end of MEAS_DATA is reached
                trigStop = True
            except ValueError:
                pass
            except socket.error as e:
                # EWOULDBLOCK is raised if no data is received (non-blocking)
                if e.args[0] != errno.EWOULDBLOCK:
                    raise

            else:
                # typically once per second; frameLst != []
                skipData,frameLst,coPhLst = pickle.loads(dataPck)
                allSkipData += skipData

                if EVAL_PICKLE and EXCLUDE_SAT != []:
                    frameLst,coPhLst = exclSats(frameLst,coPhLst,EXCLUDE_SAT)

                cpLst,noPhaseErr = prepCodePhase(coPhLst,noPhaseErr)
                satPosLst,satResLst,errLst,swpLst,actSats,gpsTime \
                                  = evalData(frameLst,cpLst,errLst,swpLst)
                recPosLst,failLst = ecefPositions(satResLst,ecefPosStat,
                                                  ecefViewPos)
                POS_LIST += recPosLst
                FAIL_LIST += failLst

                gpsUI.printTime(gpsTime)

                nof += 1
                idFrames  = list(filter(lambda item: 'ID' in item,frameLst))
                if len(idFrames) > 0 or nof % 6 == 0:    # once in 6 sec
                    nof = 0                              # for synchronisation
                    swpTime += 6
                    gpsUI.printSatData(frameLst,actSats,errLst,swpLst)
                    errLst,swpLst = {},{}

                if len(satPosLst) > 0:
                    gpsUI.printSatPos(satPosLst,ecefViewPos)

                if len(recPosLst) > 0:
                    ecefPosStat,ecefAllPos,recPosLst,lastPosTime \
                        = ecefStatistics(ecefPosStat,ecefAllPos,
                                         recPosLst,lastPosTime)

                if len(recPosLst) > 0:
                    if firstMeanPos is None:
                        firstMeanPos = ecefPosStat[0]
                        geoFirstPos = gpslib.ecefToGeo(firstMeanPos)
                        ecefViewPos = firstMeanPos

                    geoMeanPos = gpslib.ecefToGeo(ecefPosStat[0])
                    gpsUI.printStat(ecefPosStat,geoMeanPos)

                    for recPos in recPosLst:
                        geoPos = gpslib.ecefToGeo(recPos[1:])
                        geoPosTrack.append(geoPos)
                        loc = gpslib.locDistFromLatLon(geoFirstPos,geoPos)
                        locTrack.append(loc)
                    gpsUI.printTrack(locTrack)

                    meanSecPos = meanSecPosition(recPosLst)
                    geoSecPos = gpslib.ecefToGeo(meanSecPos)
                    geoSecTrack.append(geoSecPos)
                    meanSec = gpslib.locDistFromLatLon(geoFirstPos,geoSecPos)
                    meanSecTrack.append(meanSec)
                    gpsUI.printMeanSecTrack(meanSecTrack)

                gpsUI.printErrors(allSkipData//SMP_STREAM,len(OUTLIER_LIST),
                                  len(FAIL_LIST),noPhaseErr)

                for satNo in coPhLst:
                        COPH_LIST[satNo] = COPH_LIST[satNo]+coPhLst[satNo] \
                                     if satNo in COPH_LIST else coPhLst[satNo]
                FRAME_LIST += frameLst
                SATRES_LIST += satResLst

            # ---- end of try/else ------------

            if trigShowMap:
                gpsUI.showMap(geoSecTrack[gstStart:],geoPosTrack[gptStart:])

            if trigSweep or (swpTime>=SWEEP_INTERVAL and SWEEP_INTERVAL>0):
                if recvAddr is not None:
                    sockUDP.sendto(b'SWEEP',recvAddr)
                swpTime = 0

            if not evalStarted and trigStart:
                clearAllData()
                gpsUI.clearAll()
                params = gpsUI.params.copy()
                setGlobalParams(params)
                if LOAD_EPHEM:
                    EPHEMERIDES = loadEphemerides(DATA_PATH,EPHEM_FILE,LIVE_MEAS)
                if EVAL_PICKLE:
                    MEAS_DATA = loadMeasData(BIN_PATH,BIN_DATA)
                    trigStart = MEAS_DATA is not None
                else:
                    pckMeasParam = pickle.dumps(params)
                    if recvAddr is not None:
                        sockUDP.sendto(b'START'+pckMeasParam,recvAddr)
                if trigStart:
                    gpsUI.activateWidgets(False)
                    evalStarted = True
                    resetAll=True

            if trigStop:
                evalStarted = False
                if recvAddr is not None:
                    sockUDP.sendto(b'STOP',recvAddr)
                if SAVE_EVAL_RES:
                    saveResults(locTrack,meanSecTrack,DATA_PATH,params)
                if SAVE_TRACK:
                    saveGeoTrack(geoSecTrack,DATA_PATH)
                if SAVE_EPHEM:
                    saveEphemerides(DATA_PATH,EPHEM_FILE,gpsTime)
                gpsUI.activateWidgets(True)

            if trigClose:
                if recvAddr is not None:
                    sockUDP.sendto(b'CLOSE',recvAddr)
                MEAS_RUNNING = False

            gpsUI.setPrintScale(meanSec,zoom,evalStarted)
            gpsUI.updateCanvas()

    except BaseException:
        printException()
        if recvAddr is not None:
            sockUDP.sendto(b'CLOSE',recvAddr)

    else:
        params = gpsUI.params.copy()
        saveParameters(DATA_PATH,params)

    finally:
        sockUDP.close()


# ------- main ----------------------------------------------------------------

if __name__=='__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--param", type=str,
                        help="path to parameter file (JSON)")
    parser.add_argument("--port", type=int,
                        help="UDP port number")
    params = None

    args = parser.parse_args()

    if args.param is not None:
        try:
            with open(args.param, "r") as f:
                params = json.load(f)

        except FileNotFoundError:
            print(f"error: file '{args.param}' not found\n")
            exit(1)
        except json.JSONDecodeError:
            print(f"error: '{args.param}' is not a valid JSON file.\n")
            exit(1)

    if args.port is not None:
        if args.port<PORT_MIN or args.port>PORT_MAX:
            print(f"error: PORT must be in range {PORT_MIN} to {PORT_MAX}\n")
            exit(1)
        PORT_EVAL = args.port
        
    print()
    print(f'gpseval: udp port is {PORT_EVAL}\n')

    processData(params)
