# SPDX-FileCopyrightText: Copyright (C) 2023 Andreas Naber <annappo@web.de>
# SPDX-License-Identifier: GPL-3.0-only

from datetime import datetime
import numpy as np
from os.path import dirname,abspath,join,normpath

# globals are imported by
# 1: gpsrecv.py, 2: gpseval.py, 3: gpsui.py, 4: gpslib.py, 5: devlib.py
# ========== supported devices ===============================================

RTL_SDR = 0                       # (1,3) id of receiver RTL-SDR
AIRSPY  = 1                       # (1,3) id of receiver Airspy
RTL_SMP_RATES = (2048,2304,2400)  # (1,3) kS/s; sample rates (max 4 entries)
SPY_SMP_RATES = (2500,6000,10000) # (1,3) kS/s; sample rates (max 4 entries)

# ---- parameters for measurement --------------------------------------------

RECEIVER = RTL_SDR         # (1,2) used device
SMP_RATE_KSPS = 2048       # (1,2,4) sample rate in kS/s (see above)
NO_CODES = 30              # (1,2) number of C/A codes in each reading;
                           # corresponds to length of sample stream in ms;
                           # rate of position fixings is ~1000/NO_CODES per s;
                           # available are (8,10,12,16,20,24,30,40,50)
LIVE_MEAS = False          # (1,2) True if real-time positioning
MEAS_TIME = 0              # (1,2) in sec; measurement time (0 is unlimited)
SKIP_DATA = 0.1            # (1,2) in sec; skip initial samples
SWEEP_INTERVAL = 0         # (2) in s; period for searching new sats, 0=never
MIN_SAT = 3                # (2) min number of sats for positioning;
                           # typically 4; 3 is possible if CONF_HEIGHT=True
MAX_SAT = 12               # (1,2) max number of satellites
EXCLUDE_SAT = ()           # (1,2) PRN list; exclude sats (e.g. unhealthy)

# ---- saving and loading data -----------------------------------------------

SAVE_TRACK = False         # (2) save track of fixed positions as gpx file
SAVE_EVAL_RES = False      # (2) save results of gpseval in JSON files:
                           # code phases, subframes, satellite infos, fixes
SAVE_PICKLE = False        # (1,2) save results of gpsrecv in pickle file
LOAD_PICKLE = False        # (2) evaluate pickle file instead of live data
SEND_OVER_UDP = True       # (1,2) can be set False if SAVE_PICKLE = True
SAVE_EPHEM = True          # (2) ephemerides from a first run can be used
LOAD_EPHEM = True          # (2) for following measurements; valid for ~2h

# ---- folder and files ------------------------------------------------------

SRC_PATH = dirname(abspath(__file__))
                           # absolute path to source files
DATA_PATH = join(normpath(join(SRC_PATH,'../data')),'')
                           # used for loading and saving data and ephemerides
                           # (1,2,3) absolute path to data folder
WEB_PATH = join(normpath(join(SRC_PATH,'../web')),'')
                           # (3) home directory of web server; html files
BIN_DATA = 'rtlsdr.iq8'    # (1,2) filename of IQ data or pickle data;
                           # IQ for RTL_SDR 2 x 8 bit and AIRSPY 2 x 16 bit
DLL_DIR    = r"C:\Airspy"  # (5) folder for airspy libraries on Windows

# ---- RTL-SDR ---------------------------------------------------------------

RTL_FREQ_CORR = 0          # (1,2) in ppm; frequency correction of RTL-SDR
                           # typical values are between -2 and +2

# ------- positioning --------------------------------------------------------

POS_AVG_IN_SEC = 1         # (2) in s; time for averaging mean position;
                           # (2) 0 corresponds to continuous averaging
MIN_OUT_DIST = 500         # (2) in m;  for identifying outliers
MAX_SPEED = 60             # (2) in m/s (216 km/h); to determine outliers
CONF_HEIGHT = False        # (2) if True, HEIGHT is used as another boundary
                           # condition for positioning
HEIGHT = 0                 # (2) in m; GPS height (not mean sea level)
HEIGHT_DEV = 5             # (2) in m; standard deviation of HEIGHT
OBS_AREA = (49, 8)         # (2) lat/lon in deg; approx. location (> 100 km);
                           # enables satellite view before position fixing

# -------- C/A code correlation ----------------------------------------------

CORR_AVG = 8               # (1,2) max is NO_CODES
                           # average number of FFTs for C/A code correlation
CORR_MIN = 8               # (1,2) required amplitude of correlation peak
                           # as signal-to-noise ratio
SWEEP_CORR_AVG = 4         # (1,2) similar to CORR_AVG; for sat search

# ------- UDP settings -------------------------------------------------------

IP_EVAL = '127.0.0.1'      # (1) IP address of computer running gpseval;
                           # default is local (127.0.0.1)
PORT_EVAL = 61431          # (1,2,3) port for sending to gpseval
                           # set to 49152 - 65536 if already assigned
PORT_RECV = PORT_EVAL + 1  # (1,2,3) port for sending to gpsrecv
UDP_BUF_DATA = 65504       # (2) max payload for udp messages
UDP_BUF_MSG = 1024         # (1,2) buffer size for single commands
IP_ALL = ''                # (2) gpseval accepts data from all IP addresses

# ------ further system parameters  ------------------------------------------

SMP_RATE = 1000*SMP_RATE_KSPS   # (1,4) samples per second
SMP_CODE = SMP_RATE_KSPS        # (1,2,4) interpolated samples for C/A codes
SMP_STREAM = NO_CODES*SMP_CODE  # (1,2,4) number of samples for each reading
