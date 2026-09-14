# SPDX-FileCopyrightText: Copyright (C) 2023 Andreas Naber <annappo@web.de>
# SPDX-License-Identifier: GPL-3.0-only

from datetime import datetime
import numpy as np
from os.path import dirname,abspath,join,normpath

# variables are imported by
# 1: gpsrecv.py, 2: gpseval.py, 3: gpsui.py, 4: gpslib.py, 5: devlib.py
# ========== supported devices (see device parameters) =======================

RTL_SDR    = 0              # (1) possible sample rates: 2048,2304,2400
AIRSPY_R2  = 1              # (1) possible sample rates: 2500,5000,10000
                            # (5000 is realized by decimation)

# ---- parameters for measurement --------------------------------------------

RECEIVER = RTL_SDR         # (1) used device
SMP_RATE_KHZ = 2048        # (1,2,4) sample rate in kHz (see above)
NO_CODES = 30              # (1,2,3,4) number of C/A codes in each reading;
                           # corresponds to length of sample stream in ms;
                           # rate of position fixings is ~1000/NO_CODES per s;
                           # available are (8,10,12,16,20,24,30,40,50)
LIVE_MEAS = False          # (1) True: real-time positioning, False: BIN_DATA
MEAS_TIME = 0              # (1) in sec; measurement time (0 is unlimited)
SKIP_STREAMS = 10          # (1) skip initial sample streams
SWEEP_ALL_DT = 0           # (2) in s; period for searching new sats, 0=never
MIN_SAT = 3                # (2) min number of satellites for positioning;
                           # typically 4; 3 is possible if CONF_HEIGHT=True
MAX_SAT = 11               # (1) max number of satellites (less demanding)
EXCLUDE_SAT = ()           # (1) PRN list; exclude satellites (e.g. unhealthy)

# ---- saving and loading data -----------------------------------------------

SAVE_TRACK = False         # (2) save track of fixed positions as gpx file
SAVE_EVAL_RES = False      # (2) save results of gpseval in JSON files:
                           # code phases, subframes, satellite infos, fixes
                           # filenames are f'{SAVE_DATE}_(data type).json)'
SAVE_PICKLE = False        # (1) save results of gpsrecv in pickle file
                           # filename is f'..._{SAVE_DATE}.pickle'
LOAD_PICKLE = False        # (2) evaluate pickle file instead of live data
SEND_OVER_UDP = True       # (1) can be set False if SAVE_PICKLE = True
SAVE_EPHEM = True          # (2) ephemerides collected in a first run can be
LOAD_EPHEM = True          # used for following measurements; valid for ~2h

# ---- folder and files ------------------------------------------------------

REL_PATH = '../data'       # relative path from 'src' to data folder;
                           # used for loading and saving data and ephemerides
BIN_DATA = 'rtlsdr.iq8'    # (1) filename of IQ data (integer)
                           # RTL_SDR: 2 x 8 bit; AIRSPY: 2 x 16 bit
PICKLE_FILE = ''           # (2) data for evaluation if LOAD_PICKLE=True

# ---- RTL-SDR ---------------------------------------------------------------

SDR_FREQCORR = 0           # (1) in ppm; frequency correction of RTL-SDR
                           # typical values are between -2 and +2

# ---- Airspy R2 -------------------------------------------------------------

FIR_FILTER = False         # (1) aliasing filter for decimation mode (5000kHz);
                           # filter reduces noise but needs processing power
                                           
# ------- positioning --------------------------------------------------------

POS_AVG_IN_SEC = 1         # (2) in s; time for averaging mean position;
                           # (2) 0 corresponds to continuous averaging
MIN_OUT_DIST = 500         # (2) in m;  for identifying outliers
MAX_SPEED = 60             # (2) in m/s (216 km/h); to determine outliers
CONF_HEIGHT = False        # (2) if True, HEIGHT is used as another boundary
                           # condition for positioning
HEIGHT = 0                 # (2) in m; GPS height (not mean sea level)
HEIGHT_DEV = 5             # (2) in m; standard deviation of HEIGHT
APPROX_LOC = (8, 49)       # (2) lon/lat in deg; approx. location of receiver;
                           # allows to view satellites before fixing position
                           
# -------- C/A code correlation ----------------------------------------------

CORR_AVG = 8               # (1) max is NO_CODES
                           # average number of FFTs for C/A code correlation
CORR_MIN = 8               # (1) required amplitude of correlation peak
                           # as signal-to-noise ratio
SWEEP_CORR_AVG = 4         # (1) similar to CORR_AVG; for sat search
                            
# ------- UDP settings -------------------------------------------------------

UDP_IP = '127.0.0.1'       # (1) IP address of computer running gpseval;
                           # default is local (127.0.0.1);
                           # WSL: use IP of Windows computer;
                           # might require firewall settings if not local
UDP_PORT = 61431           # (1,2,3) port for sending to gpseval
                           # set to 49152 - 65536 if already assigned
UDP_PORT_2 = UDP_PORT + 1  # (1,2,3) port for sending to gpsrecv
UDP_BUFSIZE_1 = 65504      # (2) max payload for udp messages 
UDP_BUFSIZE_2 = 1024       # (1) buffer size for single commands
UDP_ALL = ''               # (2) accept all IP addresses (gpsrecv)
UDP_WAIT_TIME = 0.1        # (2) in seconds

# ------ user interface  -----------------------------------------------------

TRACK_COL = 'red'          # (3) color of track on map
TRACK_WEIGHT = 3           # (3) line thickness on map
MARKER_SIZE = 10           # (3) size of marker for last position on map
MARKER_COL = 'blue'        # (3) color of marker on map
TRACK2_COL = 'blue'        # (3) color of track 2 on map
TRACK2_WEIGHT = 1          # (3) line 2 thickness on map
SCALE_THRES = 1500         # (3) in m; threshold for scaling of graph in km
FIG_SIZE = (9,7)           # (2) in inch; initial size of canvas
FONT_SIZE = 10             # (2) size of font
PLOT_SCALE = 500           # (2) in m; scale of graph for track;
                           # (2) plot set to -PLOT_SCALE..+PLOT_SCALE
POS_SIZE = 1.0             # (2) size of marker for single position on track

# ------ further system parameters  ------------------------------------------

SMP_RATE = 1000*SMP_RATE_KHZ    # (1,4) samples per second
SMP_CODE = SMP_RATE_KHZ         # (1,2,4) interpolated samples for C/A codes
SMP_STREAM = NO_CODES*SMP_CODE  # (1,2,4) number of samples for each reading

DLL_DIR    = r"C:\Airspy"       # (5) folder for airspy libraries on Windows
SRC_PATH = dirname(abspath(__file__))
DATA_PATH = join(normpath(join(SRC_PATH,REL_PATH)),'')  # (1,2,3)
SAVE_DATE = datetime.now().strftime("%y%m%d_%H%M%S") # (1,2) used in data files

MY_FLOAT = np.float32           # (1,2,4) for arrays; faster than 64-bit
MY_COMPLEX = np.complex64       # (1,2,4)
