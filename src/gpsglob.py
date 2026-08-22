# SPDX-FileCopyrightText: Copyright (C) 2023 Andreas Naber <annappo@web.de>
# SPDX-License-Identifier: GPL-3.0-only

from datetime import datetime
import numpy as np
from os.path import dirname,abspath,join,normpath

# ========== global variables ===============================
# are imported by 
# 1: gpsrecv.py, 2: gpseval.py, 3: gpsui.py, 4: gpslib.py, 5: airspylib.py

MEAS_TIME = 6000           # (1) in sec; gpsrecv is closed after this period
LIVE_MEAS = True           # (1) True for real-time navigation
BIN_DATA = 'test.bin'      # (1) filename for IQ data if LIVE_MEAS=False
START_STREAM = 0           # (1) skip initial data streams
                           # in units of stream length (NGPS bytes)
SWEEP_ALL_DT = 0           # (2) in sec; period for searching new sats, 0 = never
SAVE_TRACK = False         # (2) save track of fixed positions as gpx file
SAVE_EVAL_RES = False      # (2) save results of gpseval in JSON files:
                           # code phases, subframes, satellite infos,
                           # and position fixes                           
SAVE_PICKLE = False        # (1) save results of gpsrecv in pickle file;
                           # filename is f'{SAVE_DATE}_gpsResult.pickle)'
LOAD_PICKLE = False        # (2) evaluate pickle file instead of live data
PICKLE_FILE = ''           # (2) data to use for evaluation 
SEND_OVER_UDP = True       # (1) can be set False if SAVE_PICKLE = True
SAVE_EPHEM = True          # (2) ephemerides collected in a first run can be 
LOAD_EPHEM = True          # used for following measurements; valid for ~2h  
EPHEM_FILE = 'gpsEphem.json' # (2) filename of saved ephemerides

# ---- pathes loading and saving data --------------------------------

SAVE_DATE = datetime.now().strftime("%y%m%d_%H%M%S")  
                           # (1,2) used in filenames for saving results
REL_PATH = '../data'       # relative path from 'src' to data folder
                           # used for loading and saving data and ephemerides
SRC_PATH = dirname(abspath(__file__))
DATA_PATH = join(normpath(join(SRC_PATH,REL_PATH)),'')  # (1,2,3)

# ---- device RTL-SDR -------------------------------------------------

RTL_SDR = 0                # (1) CODE_SAMPLES=2048; up to 2400 is possible
SDR_FREQCORR = 0           # (1) in ppm; frequency correction of rtl-sdr stick

# ---- device Airspy --------------------------------------------------

AIRSPY_R2 = 1               # (1) CODE_SAMPLES only 2500 or 10000
SAMPLE_QUEUE_SIZE = 100     # (5) one entry has 65536 samples (numpy.complex64)
DLL_DIR = r"C:\Airspy"      # (5) folder for airspy libraries on Windows
                                           
# ---- system parameters ---------------------------------------------

RECEIVER = RTL_SDR          # (1) used receiver
CODE_SAMPLES = 2048         # (1,2,4) length of interpolated C/A codes (=1ms)
                            # depends on receiver (see above)
SAMPLE_RATE = 1000*CODE_SAMPLES  # (1,2,4) samples per second
N_CYC = 32                   # (1,2,4) currently possible are (32,16,8);
                            # 8 needs fast processor & many cores
                            # adjust IT_SWEEP, IT_SWEEP_ALL accordingly
NGPS = N_CYC*CODE_SAMPLES   # (1,2,4) number of samples for each reading

# ------- device dependent parameters ---------------------------

MIN_SAT = 4                # (2) minimum number of satellites for positioning
                           # typically 4; 3 is possible if CONF_HEIGHT is set
                           # True in user interface (not recommended)
MAX_SAT = 11               # (1) limits number of used satellites, e.g. if 
                           # computer is slow 
IT_SWEEP = 40              # (1) for search of single satellite in SatStream()
IT_SWEEP_ALL = 10          # (1) for global search of satellites
                           # both IT values should be ok even for older 
                           # computers; lower values avoid (harmless) data skips;
                           # depend on CODE_SAMPLE and SWEEP_CORR_AVG!
                           
# ------- positioning ---------------------------------------------

POS_AVG_IN_SEC = 1         # (2) in s; time for averaging mean position; 
                           # (2) 0 corresponds to continuous averaging                 
MIN_OUT_DIST = 500         # (2) in m;  for identifying outliers
MAX_SPEED = 60             # (2) in m/s; 216 km/h; to determine outliers
CONF_HEIGHT = False        # (2) if True HEIGHT is used as another boundary
                           # condition for positioning
HEIGHT = 0                 # (2) in m; GPS height (not mean sea level); 
                           # (2) both values can be set also in UI 
HEIGHT_DEV = 5             # (2) in m; standard deviation of HEIGHT
LSF_MAX_IT = 15            # (2) max number of iteration for LSF
MAX_RESIDUAL = 1.0E-07     # (2) max deviation for LSF
LSF_WEIGHT = True          # (2) use weight function in LSF 

# -------- C/A code correlation ----------------------------------

CORR_AVG = 8                # (1) passed to SatStream - max is N_CYC
                            # average number of FFTs for C/A code correlation
CORR_MIN = 8                # (1) required amplitude of correlation peak 
                            # in units of standard deviations
SWEEP_CORR_AVG = 4          # (1) similar to CORR_AVG; speeds up calculation if 
                            # smaller; precision is less important for sweep

# ---------- sweep ----------------------------------------------

MIN_FREQ = -5000.0          # (1,4) in Hz; lowest possible doppler frequency
MAX_FREQ = +5000.0          # (1,4) in Hz; highest possible doppler frequncy
STEP_FREQ = 200             # (1,4) in Hz; step size for searching satellite's
                            # doppler frequencies
                            
# ------ user interface  -------------------------------------------

SHOW_MAP_HTML = DATA_PATH + 'showMap.html'
                           # (3) path and filename for saved map & track
TRACK_COL = 'red'          # (3) color of track on map
TRACK_WEIGHT = 3           # (3) line thickness on map
MARKER_SIZE = 10           # (3) size of marker for last position on map 
MARKER_COL = 'blue'        # (3) color of marker on map
TRACK2_COL = 'blue'        # (3) color of track 2 on map
TRACK2_WEIGHT = 1          # (3) line 2 thickness on map 
SCALE_THRES = 1500         # (3) in m; threshold for scaling of graph in km

FIG_SIZE = (9,7)           # (2) in inch; initial size of canvas
PLOT_SCALE = 500           # (2) in m; scale of graph for track; 
                           # (2) plot initially set to -PLOT_SCALE..+PLOT_SCALE
POS_SIZE = 1.0             # (2) size of marker for single position on track

# ------- UDP settings ------------------------------------------

UDP_IP = '127.0.0.1'       # (1) IP address of computer running gpseval;
                           # default is local (127.0.0.1)
                           # might require firewall settings if not local
UDP_PORT = 61431           # (1,2,3) port for sending to gpseval
UDP_PORT_2 = UDP_PORT + 1  # (1,2,3) port for sending to gpsrecv
                           # ports in range 49152 to 65536 are free to use
UDP_BUFSIZE_1 = 65504      # (2) max payload for udp messages 
                           # 11 sats & N_CYC=32: max pickle size is ~14000 
                           # 11 sats & N_CYC=16: max pickle size is ~21000
UDP_BUFSIZE_2 = 1024       # (1) buffer size for single commands
UDP_ALL = ''               # (2) accept all IP addresses
UDP_WAIT_TIME = 0.1        # (2) in seconds 

# ------ floating point types used in arrays -------------------------
# 32-bit types overall ~1.4 times faster than 64-bit

MY_FLOAT = np.float32       # (1,2,4)
MY_COMPLEX = np.complex64   # (1,2,4)



