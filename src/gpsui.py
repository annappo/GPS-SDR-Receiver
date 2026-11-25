# SPDX-FileCopyrightText: Copyright (C) 2023 Andreas Naber <annappo@web.de>
# SPDX-License-Identifier: GPL-3.0-only

from gpsglob import (
    DATA_PATH,WEB_PATH,PORT_MIN,PORT_MAX,RTL_SDR,AIRSPY,
    RTL_SMP_RATES,SPY_SMP_RATES)
import logging
logging.getLogger("matplotlib").setLevel(logging.ERROR)

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.widgets import (
    Button,CheckButtons,TextBox,Slider,RangeSlider,RadioButtons)
import matplotlib.lines as mlines
import matplotlib.colors as mcolors
from matplotlib.backends.qt_compat import QtCore,QtWidgets
from matplotlib.patches import Rectangle
import gpslib
import numpy as np
import datetime
import webbrowser
from  pathlib import Path
import sys
import folium
from folium.plugins import HeatMap
import http.server
import threading
import socket
import pyperclip
from os.path import basename,dirname,abspath,join,normpath,isfile,relpath


# ------ globals  ------------------------------------------------------------

# a fixed color for each PRN number from 1 to 32 taken from CSS4_COLORS
SAT_COL_LST = [None,'lightgray','blue','brown','cyan','darkblue','crimson',
              'darkred','black','orange','magenta','red','yellow','darkgreen',
              'gray','violet','darkgrey','olive','lightgreen','blueviolet',
              'chocolate','gold','darkorange','greenyellow','darkgoldenrod',
              'sienna','teal','wheat','pink','aquamarine','orangered','salmon',
              'tan']

MIN_SAT_NO = 1
MAX_SAT_NO = len(SAT_COL_LST) - 1             # limits of color array
SHOW_MAP_HTML = WEB_PATH + 'showMap.html'     # default name for folium map
HELP_HTML = 'help.html'                       # help web page based on help.md
BIN_PATH = DATA_PATH                          # for IQ and pickle data
FIG_EDGE_COL = "gray"                         # edgecolor of matplotlib figure

FIG_SIZE = (9,7)           # in inch; initial size of canvas
FONT_SIZE = 10             # size of font
PLOT_SCALE = 500           # in m; scale of graph for track
SCALE_THRES = 1500         # in m; threshold for scaling of graph in km

TRACK_MS = 1.0             # marker size of track
TRACK_LW = 0.1             # line width of track
TRACK_COL = 'red'          # color of track (mean position, 1 sec)
CLOUD_COL = 'blue'         # color of point cloud (all positions)
CLOUD_MS = 0.1             # marker size of cloud points

MAP_TRACK_LW = 3           # line thickness on map
MAP_TRACK_COL = 'red'      # color of track on map
MAP_LP_MS = 10             # size of marker for last position on map
MAP_LP_COL = 'blue'        # color of marker for last position on map


# ----- find free port for Webserver -----------------------------------------

def find_free_port():
    port = PORT_MIN
    while port < PORT_MAX:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                port += 1
                continue

    raise RuntimeError("No free port for Server available")


# ----- class GpsUI for user interface ---------------------------------------

class GpsUI():
    winTitle = 'GPS Tracking using SDR-Receiver'
    satPosUpdate = 50          # in units of 6s, max change ~0.05 rad

    def __init__(self,params,autoScale=True):
        # variables for callback functions
        self.params = params.copy()
        self.geoMeanPosLat = 0
        self.geoMeanPosLon = 0
        self.geoViewPos = params['OBS_AREA']
        self.ecefViewPos = [0,0,0]
        self.MaxPosDiff = 100000               # in m; for updating ecefViewPos
        self.plotCenter = None
        self.trackEvent = None
        self.trigStart = False
        self.trigStop = False
        self.trigClose = False
        self.trigSweep = False
        self.trigShowMap = False
        self.resetStats = False
        self.zoom = 1                           # 1, 0.5, or 2
        self.txtHeight = str(params['HEIGHT'])
        self.confHeight = params['CONF_HEIGHT']
        self.heatMap = False
        self.optSize = None

        self.legHnd = []                        # legend handle for polar plot
        self.satPosLst = {}                     # positions in ecef coordinates
        self.liveMode = False                   # is True if meas mode is live
        self.startTime = 0                      # time of first position fix
        self.mask = {}                          # saves refs of plot and events
        self.vdW,self.vdH = 750,150             # virtual text display W x H
        self.vdL = (self.vdH-np.asarray(
                    range(0,170,10)))/self.vdH  # general line numbers
        self.vdMaxSat = 12                      # max satellite no for display
        self.maxSatPos = 20                     # max length of satPosLst
        self.secTrack = None                    # for track in browser

        # create figure for plots
        plt.rcParams.update({'font.size': FONT_SIZE})
        self.fig = plt.figure(figsize=FIG_SIZE)
        # shift toolbar to bottom of figure
        win = self.fig.canvas.manager.window
        toolbar = self.fig.canvas.toolbar
        win.addToolBar(QtCore.Qt.ToolBarArea.BottomToolBarArea, toolbar)
        for action in toolbar.actions():
            widget = toolbar.widgetForAction(action)
            if isinstance(widget, QtWidgets.QLabel):
                action.setVisible(False)        # switch off coordinates
        # create axes for plots
        spec = self.fig.add_gridspec(2,2)
        self.axTxt = self.fig.add_subplot(spec[0, :])
        self.axTxt.set_axis_off()
        self.axTxt2 = self.fig.add_subplot(spec[:])
        self.axTxt2.set_axis_off()
        self.axPos = self.fig.add_subplot(spec[1, 0])
        self.axSat = self.fig.add_subplot(spec[1, 1],projection='polar')
        self.fig.canvas.header_visible = False
        self.fig.canvas.manager.set_window_title(self.winTitle)
        self.fig.patch.set_edgecolor(FIG_EDGE_COL)
        self.fig.patch.set_linewidth(2)
        # initialize plots & Events
        self.initInfoText()
        self.initStatsText()
        self.axPos.callbacks.connect('xlim_changed',self.on_xlim_change)
        self.axPos.callbacks.connect('ylim_changed',self.on_ylim_change)
        self.initTrackPlot(PLOT_SCALE,CLOUD_MS,CLOUD_COL,
                           TRACK_MS,TRACK_LW,TRACK_COL)
        self.mapZoom = self.calcMapZoom(2*PLOT_SCALE)  # for track on map
        self.initSatPlot()
        self.initButtons(autoScale)
        self.changeKeymap()
        self.fig.canvas.mpl_connect('key_press_event', self.onKeypress)
        # bring window to foregrund; block is False for interactive mode on
        plt.ion()
        plt.show()
        # local webserver for showing track in webbrowser
        path = Path.cwd() / SHOW_MAP_HTML
        self.html_path = path.resolve()
        self.http_server = None
        self.http_thread = None
        self.startHttpServer()


    def changeKeymap(self):
        mpl.rcParams['keymap.save'] = ['ctrl+s','cmd+s']
        mpl.rcParams['keymap.fullscreen'] = []
        mpl.rcParams['keymap.home'] = []
        mpl.rcParams['keymap.back'] = []
        mpl.rcParams['keymap.forward'] = []
        mpl.rcParams['keymap.pan'] = []
        mpl.rcParams['keymap.zoom'] = []
        mpl.rcParams['keymap.help'] = []
        mpl.rcParams['keymap.quit'] = []
        mpl.rcParams['keymap.quit_all'] = []
        mpl.rcParams['keymap.grid'] = []
        mpl.rcParams['keymap.grid_minor'] = []
        mpl.rcParams['keymap.yscale'] = []
        mpl.rcParams['keymap.xscale'] = []
        mpl.rcParams['keymap.copy'] = []


    def initTrackPlot(self,plotScale,trk1ms,trk1col,trk2ms,trk2lw,trk2col):
        # plot for tracking positions
        trackX = [0]
        trackY = [0]
        posL, = self.axPos.plot(trackX,trackY,'o',ms = trk1ms,color=trk1col)
        self.axPos.axis('equal')
        self.axPos.set_xlim(-plotScale,+plotScale)  # triggers on_xlim_change
        self.axPos.set_ylim(-plotScale,+plotScale)  # triggers on_ylim_change
        self.axPos.grid(ls = '--')
        self.mask['trk'] = posL
        posL, = self.axPos.plot(trackX,trackY,'-o',ms=trk2ms,lw=trk2lw,
                                color=trk2col)
        self.mask['sectrk'] = posL


    def initInfoText(self):
        # text output - satellite information
        xs = np.asarray([0,50,100,150,220,280,310])/self.vdW  # tabs for data

        startL = self.axTxt.text(xs[0],self.vdL[0],'')
        self.mask['startTime'] = startL
        timeL = self.axTxt.text(xs[4]+10/self.vdW,self.vdL[0],'')
        self.mask['time'] = timeL

        keys = ['PRN','AMP','COR','FRQ','TOW','ID','EPH']
        for i,key in enumerate(keys):
            self.axTxt.text(xs[i],self.vdL[2],key)
        dataL = []
        for i in range(self.vdMaxSat):
            dataL.append({})
            for j,key in enumerate(keys):
                dataL[i][key] = self.axTxt.text(xs[j],self.vdL[i+3],'')
        self.mask['data'] = dataL


    def initStatsText(self):
        # statistics of calculated positions
        xst = np.asarray([400,420,520,570])/self.vdW    # tabs for statistics
        self.axTxt.text(xst[0],self.vdL[0],'ECEF coordinates / m')
        self.axTxt.text(xst[1],self.vdL[2],'MEAN')
        self.axTxt.text(xst[2],self.vdL[2],'SD')
        self.axTxt.text(xst[3],self.vdL[2],'SD of MEAN')
        self.axTxt.text(xst[0],self.vdL[3],'X:')
        self.axTxt.text(xst[0],self.vdL[4],'Y:')
        self.axTxt.text(xst[0],self.vdL[5],'Z:')
        estL = self.axTxt.text(xst[3],self.vdL[0],'')
        meanXL = self.axTxt.text(xst[1],self.vdL[3],'')
        meanYL = self.axTxt.text(xst[1],self.vdL[4],'')
        meanZL = self.axTxt.text(xst[1],self.vdL[5],'')
        sdXL = self.axTxt.text(xst[2],self.vdL[3],'')
        sdYL = self.axTxt.text(xst[2],self.vdL[4],'')
        sdZL = self.axTxt.text(xst[2],self.vdL[5],'')
        sdmXL = self.axTxt.text(xst[3],self.vdL[3],'')
        sdmYL = self.axTxt.text(xst[3],self.vdL[4],'')
        sdmZL = self.axTxt.text(xst[3],self.vdL[5],'')
        self.mask['est'] = estL
        self.mask['mean'] = (meanXL,meanYL,meanZL)
        self.mask['sd'] = (sdXL,sdYL,sdZL)
        self.mask['sdm'] = (sdmXL,sdmYL,sdmZL)

        xmp = np.asarray([400,470,620])/self.vdW    # tabs for mean positions
        self.axTxt.text(xmp[0],self.vdL[7],'MEAN LAT/LON/HEIGHT')
        meanPosHL = self.axTxt.text(xmp[0],self.vdL[8],'')
        meanPosLL = self.axTxt.text(xmp[1],self.vdL[8],'')
        self.mask['meanPos'] = (meanPosHL,meanPosLL)

        noCodesL = self.axTxt.text(xmp[0],self.vdL[10],
                    'Skipped data blocks (%dms)'%(self.params['NO_CODES']))
        outDistL = self.axTxt.text(xmp[0],self.vdL[11],
                    'Outliers (dr>%1.0f m)'%(self.params['MIN_OUT_DIST']))
        self.axTxt.text(xmp[0],self.vdL[12],'LSF failures')
        self.axTxt.text(xmp[0],self.vdL[13],'Phase errors')
        skipL = self.axTxt.text(xmp[2],self.vdL[10],':')
        outlierL = self.axTxt.text(xmp[2],self.vdL[11],':')
        lsfFailL = self.axTxt.text(xmp[2],self.vdL[12],':')
        phaseErrL = self.axTxt.text(xmp[2],self.vdL[13],':')
        self.mask['noCodes'] = noCodesL
        self.mask['outDist'] = outDistL
        self.mask['skip'] = skipL
        self.mask['outlier'] = outlierL
        self.mask['lsfFail'] = lsfFailL
        self.mask['phaseErr'] = phaseErrL


    def initSatPlot(self):
        css4 = mcolors.CSS4_COLORS
        lat,lon = self.geoViewPos
        self.axTxt2.text(0.60,-0.08,'View from Location:')
        satLocL = self.axTxt2.text(0.81,-0.08,'%1.1f°N, %1.1f°E'%(lat,lon))
        self.mask['satLoc'] = satLocL
       # polar plot for satellites
        self.axSat.set_xticks(np.arange(0,2*np.pi,np.pi/4),
                              ['N','NE','E','SE','S','SW','W','NW'])
        self.axSat.set_theta_zero_location("N")
        self.axSat.set_theta_direction('clockwise')
        self.axSat.set_ylim(0,90)
        self.axSat.set_yticks(range(0, 100, 10))
        self.axSat.set_yticklabels(['']+list(map(str, range(80, -10, -10))),
                                             fontsize=6)
        phi = np.asarray([0,.1])
        theta = np.asarray([150,150])  # outside graph
        satL = [None]
        for i in range(MIN_SAT_NO,MAX_SAT_NO+1):
            col = css4[SAT_COL_LST[i]]
            sat1L, = self.axSat.plot(phi,theta,'-',color=col,lw=2,)
            sat2L, = self.axSat.plot(phi[0],theta[0],'o',color=col,ms=4)
            satL.append((sat1L,sat2L))
        self.mask['sat'] = satL
        plt.rcParams["legend.labelspacing"] = 0.2  # default 0.5
        plt.rcParams["legend.handlelength"] = 1.5  # default 2.0


    def initButtons(self,autoScale):
        # define buttons & events
        T,H,G = 0.94, 0.04, 0.02

        lStart,wStart = G,0.08
        lStop,wStop = lStart+wStart+G,0.08
        lOpt,wOpt = lStop+wStop+G+wStop/2,0.12
        lSweep,wSweep = lOpt+wOpt+G,0.12
        lStats,wStats = lSweep+wSweep+G,0.12
        lClose,wClose = 1.0-0.08-G,0.08
        lHelp,wHelp = lClose-0.08-G,0.08
        lMap,wMap,tMap = 0.125,0.12,0.47
        lHeatM,wHeatM,tHeatM = lMap+wMap+0.01,0.12,tMap

        axSweep = self.fig.add_axes([lSweep,T,wSweep,H])
        btSweep = Button(axSweep,'Sat Search')
        btSweep.on_clicked(self.onBtSweep)
        self.mask['sweep'] = (axSweep,btSweep)

        axHeatM = self.fig.add_axes([lHeatM,tHeatM,wHeatM,H])
        axHeatM.set_frame_on(True)
        btHeatM = CheckButtons(axHeatM,[' Line (1s)'],[not self.heatMap])
        btHeatM.on_clicked(self.onHeatMap)
        self.mask['HeatM'] = (axHeatM,btHeatM)

        axRestart = self.fig.add_axes([lStats,T,wStats,H])
        btRestart = Button(axRestart, 'Reset Track')
        btRestart.on_clicked(self.onBtReset)
        self.mask['restart'] = (axRestart,btRestart)

        axOptions = self.fig.add_axes([lOpt,T,wOpt,H])
        btOptions = Button(axOptions, 'Options')
        btOptions.on_clicked(self.onBtOptions)
        self.mask['Options'] = (axOptions,btOptions)

        axMap = self.fig.add_axes([lMap,tMap,wMap,H])
        btMap = Button(axMap, 'Show on Map')
        btMap.on_clicked(self.onShowMap)
        self.mask['map'] = (axMap,btMap)

        axStart = self.fig.add_axes([lStart,T,wStart,H])
        btStart = Button(axStart, 'Start')
        btStart.on_clicked(self.onBtStart)
        self.mask['Start'] = (axStart,btStart)

        axStop = self.fig.add_axes([lStop,T,wStop,H])
        btStop = Button(axStop, 'Stop')
        btStop.on_clicked(self.onBtStop)
        self.mask['Stop'] = (axStop,btStop)

        axHelp = self.fig.add_axes([lHelp,T,wHelp,H])
        btHelp = Button(axHelp, 'Help')
        btHelp.on_clicked(self.onBtHelp)
        self.mask['Help'] = (axHelp,btHelp)

        axClose = self.fig.add_axes([lClose,T,wClose,H])
        btClose = Button(axClose, 'Quit')
        btClose.on_clicked(self.onBtClose)
        self.mask['Close'] = (axClose,btClose)

        axCopy = self.fig.add_axes([0.505,0.685,0.02,0.03])
        btCopy = Button(axCopy, '✎')
        btCopy.on_clicked(self.onBtCopy)
        self.mask['Copy'] = (axCopy,btCopy)
        axCopy.set_visible(False)

        tConf = 0.82
        axConfH = self.fig.add_axes([0.87,tConf,0.12, H])
        axConfH.set_frame_on(False)
        btConfH = CheckButtons(axConfH,['Height / m'],[self.confHeight])
        btConfH.on_clicked(self.onConfHeight)
        self.mask['confH'] = (axConfH,btConfH)

        axHeight = self.fig.add_axes([0.91,tConf-0.04, 0.07, H])
        tbHeight = TextBox(axHeight, '', initial=self.txtHeight,
                           textalignment='left')
        tbHeight.on_submit(self.onTbHeight)
        self.mask['height'] = (axHeight,tbHeight)

        if autoScale:
            axZoomPlus = self.fig.add_axes([0.49, 0.16, 0.03, 0.04])
            btZoomPlus = Button(axZoomPlus, '+')
            btZoomPlus.on_clicked(self.onZoomPlus)
            self.mask['zoom+'] = (axZoomPlus,btZoomPlus)

            axZoomMinus = self.fig.add_axes([0.49, 0.11, 0.03, 0.04])
            btZoomMinus = Button(axZoomMinus, '-')
            btZoomMinus.on_clicked(self.onZoomMinus)
            self.mask['zoom-'] = (axZoomMinus,btZoomMinus)

        # for callback function chooseTrack
        self.trkLines = [self.mask['trk'],self.mask['sectrk']]
        self.trkLabels = [" all", " 1s"]
        axCheck = self.fig.add_axes([0.49, 0.36, 0.07, 0.1])
        axCheck.set_frame_on(False)
        btCheck = CheckButtons(axCheck, self.trkLabels, [True,True])
        btCheck.on_clicked(self.onCheckTrack)
        self.mask['check'] = (axCheck,btCheck)


    def activateWidgets(self,actState):
        self.mask['Start'][1].set_active(actState)
        self.mask['Close'][1].set_active(actState)
        self.mask['Options'][1].set_active(actState)


    def getEvents(self):
        if self.trackEvent is not None:
            index = self.trkLabels.index(self.trackEvent)
            self.trkLines[index].set_visible(
                not self.trkLines[index].get_visible())
            self.trackEvent = None

        events = self.trigStart,self.trigStop,self.trigClose,self.trigSweep,\
                self.trigShowMap,self.resetStats,self.zoom
        self.trigStart,self.trigStop,self.trigClose,\
                self.trigSweep = False,False,False,False
        self.trigShowMap,self.resetStats,self.zoom = False,False,1

        return events,self.confHeight,self.txtHeight


    def updateCanvas(self):
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


    def printTrack(self,locTrack):
        trkX,trkY = zip(*locTrack)
        self.mask['trk'].set_xdata(trkX)
        self.mask['trk'].set_ydata(trkY)


    def printMeanSecTrack(self,meanSecTrack):
        trkX,trkY = zip(*meanSecTrack)
        self.mask['sectrk'].set_xdata(trkX)
        self.mask['sectrk'].set_ydata(trkY)


    def setPrintScale(self,loc,zoom,eval):
        xmin,xmax = self.axPos.get_xlim()
        ymin,ymax = self.axPos.get_ylim()
        if eval:
            x0,y0 = loc
        else:
            x0 = (xmin + xmax) / 2
            y0 = (ymin + ymax) / 2
        dx = (xmax - xmin) / 2
        dy = (ymax - ymin) / 2
        if x0 < xmin or x0 > xmax or y0 < ymin or y0 > ymax or zoom != 1:
            xmin = x0 - zoom*dx
            xmax = x0 + zoom*dx
            ymin = y0 - zoom*dy
            ymax = y0 + zoom*dy
            self.axPos.set_xlim(xmin,xmax)          # triggers on_xlim_change
            self.axPos.set_ylim(ymin,ymax)          # triggers on_ylim_change
            self.plotCenter = (self.geoMeanPosLat,self.geoMeanPosLon)


    # satInfo is list of tuples (tow,satNo,(x,y,z))
    def printSatPos(self,satInfo,recPos):
        posDiff = np.linalg.norm(np.array(recPos)-np.array(self.ecefViewPos))
        newPlot = (posDiff > self.MaxPosDiff)
        for tow,satNo,satPos in satInfo:
            if satNo in self.satPosLst:
                ptow = self.satPosLst[satNo][-1][0]
                if abs(tow-ptow) > self.satPosUpdate:
                    newPlot = True
                    self.satPosLst[satNo].append((tow,satPos))
            elif len(self.satPosLst) < self.maxSatPos:
                newPlot = True
                self.satPosLst[satNo] = [(tow,satPos)]
                self.legendPlot(satNo)

        if newPlot:
            self.ecefViewPos = recPos
            lat,lon,_ = gpslib.ecefToGeo(recPos)
            self.geoViewPos=[lat,lon]
            self.polarPlot(recPos)


    def legendPlot(self,satNo):
        col = mcolors.CSS4_COLORS[SAT_COL_LST[satNo]]
        line = mlines.Line2D([], [], color=col, lw=3,
                             label='PRN %02d' % (satNo))
        self.legHnd.append(line)
        leg = self.axSat.get_legend()
        if leg is not None:
            leg.remove()
        self.axSat.legend(handles=self.legHnd,loc=(1.15,-0.1),
                          fontsize='small')


    def polarPlot(self,recPos):
        lat,lon = self.geoViewPos
        self.mask['satLoc'].set_text('%1.1f°N, %1.1f°E'%(lat,lon))
        for satNo in self.satPosLst:
            phiLst,thetaLst = [],[]
            for _,satPos in self.satPosLst[satNo]:
                theta,phi = gpslib.ecefToAzimElev(recPos,satPos)
                phiLst.append(phi/180*np.pi)
                thetaLst.append(90-theta)
            sat1L,sat2L = self.mask['sat'][satNo]
            sat1L.set_xdata(phiLst)
            sat1L.set_ydata(thetaLst)
            sat2L.set_xdata(phiLst[0:1])
            sat2L.set_ydata(thetaLst[0:1])


    def printStat(self,ecefPosStat,geoMeanPos):
        mean,sd,N,out = ecefPosStat
        lat,lon,height = geoMeanPos

        self.mask['est'].set_text('(%d estimates)' % (N))
        for i in range(3):
            self.mask['mean'][i].set_text('%9.1f' % (mean[i]))
            self.mask['sd'][i].set_text('%4.1f' % (sd[i]))
            if N > 1:
                self.mask['sdm'][i].set_text('%5.1f' % (sd[i]/np.sqrt(N-1)))
            else:
                self.mask['sdm'][i].set_text('')

        self.mask['meanPos'][0].set_text('%1.6f°N, %1.6f°E, %1.1fm'\
                                         % (lat,lon,height))

        self.geoMeanPosLat = lat
        self.geoMeanPosLon = lon
        if self.plotCenter is None:
            self.plotCenter=(lat,lon)
        self.mask['Copy'][0].set_visible(True)


    def printSatData(self,frameLst,actSats,errLst,swpLst):
        frameLst.sort(key = lambda item:item['SAT'])
        dataL = self.mask['data']
        for i,sf in enumerate(frameLst):
            if i == self.vdMaxSat:
                break
            satNo = sf['SAT']
            dataL[i]['PRN'].set_text('%02d' % (satNo))
            dataL[i]['AMP'].set_text('%4.1f' % (sf['AMP']))
            dataL[i]['COR'].set_text('%4.1f' % (sf['CRM']))
            dataL[i]['FRQ'].set_text('%7.1f' % (sf['FRQ']))
            actStr ='*' if satNo in actSats else ''
            dataL[i]['EPH'].set_text('%s %s' % (sf['EPH'],actStr))
            if 'ID' in sf:
                dataL[i]['ID'].set_text('%d' % (sf['ID']))
                dataL[i]['TOW'].set_text('%d' % (sf['tow']))
            else:
                dataL[i]['ID'].set_text('')
                if satNo in errLst:
                    dataL[i]['TOW'].set_text(errLst[satNo])
                elif satNo in swpLst:
                    dataL[i]['TOW'].set_text(swpLst[satNo])
                else:
                    dataL[i]['TOW'].set_text('')

        keys = ['PRN','AMP','COR','FRQ','TOW','ID','EPH']
        for i in range(len(frameLst),self.vdMaxSat):
            for key in keys:
                dataL[i][key].set_text('')


    def printTime(self,gpsTime):
        if gpsTime is None:
            return

        if self.startTime == 0:
            self.startTime = gpsTime
            self.mask['startTime'].set_text('%s,' % (self.startTime.strftime(
                                            '%a, %d.%m.%y %H:%M:%S UTC')))

        measTime = gpsTime - self.startTime
        totSec = measTime.total_seconds()
        mh, remainder = divmod(totSec, 3600)
        mm, ms = divmod(remainder, 60)
        self.mask['time'].set_text('DT: %02d:%02d:%02d' % (mh,mm,ms))


    def printErrors(self,skipData,outlier,lsfFails,noPhaseErr,
                    noCodes=None,outDist=None):
        if noCodes is not None:
            self.mask['noCodes'].set_text('Skipped data blocks (%dms)'
                                          %(noCodes))
        self.mask['skip'].set_text(': %d' % (skipData))
        self.mask['outlier'].set_text(': %d' % (outlier))
        self.mask['lsfFail'].set_text(': %d' % (lsfFails))
        self.mask['phaseErr'].set_text(': %d' % (noPhaseErr))
        if outDist is not None:
            self.mask['outDist'].set_text('Outliers (dr>%1.0f m)'%(outDist))


    def clearAll(self):
        self.clearPolarPlot()

        self.mask['est'].set_text('')
        for i in range(3):
            self.mask['mean'][i].set_text('')
            self.mask['sd'][i].set_text('')
            self.mask['sdm'][i].set_text('')
        self.mask['meanPos'][0].set_text('')
        self.mask['Copy'][0].set_visible(False)

        keys = ['PRN','AMP','COR','FRQ','TOW','ID','EPH']
        dataL = self.mask['data']
        for i in range(self.vdMaxSat):
            for key in keys:
                dataL[i][key].set_text('')

        self.startTime = 0
        self.mask['startTime'].set_text('')
        self.mask['time'].set_text('')

        self.mask['noCodes'].set_text('Skipped data blocks (%dms)'\
                                       %(self.params['NO_CODES']))
        self.mask['skip'].set_text(':')
        self.mask['outlier'].set_text(':')
        self.mask['lsfFail'].set_text(':')
        self.mask['phaseErr'].set_text(':')


    def clearPolarPlot(self):
        newModeIsLive = self.params['LIVE_MEAS'] \
                        and not self.params['EVAL_PICKLE']

        if newModeIsLive and self.liveMode:                # don't clear plot
            return

        self.liveMode = newModeIsLive
        self.legHnd = []
        leg = self.axSat.get_legend()
        if leg is not None:
            leg.remove()
        self.satPosLst = {}
        phiLst = np.asarray([0,.1])
        thetaLst = np.asarray([150,150])  # outside graph
        for satNo in range(MIN_SAT_NO,MAX_SAT_NO+1):
            sat1L,sat2L = self.mask['sat'][satNo]
            sat1L.set_xdata(phiLst)
            sat1L.set_ydata(thetaLst)
            sat2L.set_xdata(phiLst[0:1])
            sat2L.set_ydata(thetaLst[0:1])


    def calcMapZoom(self,scale):
        return int(np.round(26 - np.log2(scale)))


    def showMap(self,secTrack,allTrack):
        trk1_vis = self.trkLines[0].get_visible()
        trk2_vis = self.trkLines[1].get_visible()
        ok_1 = trk1_vis or trk2_vis
        ok_2 = secTrack is not None and (len(secTrack) > 0)
        if not ok_1 or not ok_2 or self.plotCenter is None:
            return
        meanLat,meanLon = self.plotCenter
        m = folium.Map(location=[meanLat, meanLon],tiles='OpenStreetMap',
                       zoom_start=self.mapZoom,zoom_control=True,
                       control_scale=True)
        if trk2_vis:
            coord = [[x,y] for x,y,_ in secTrack]
            if not self.heatMap:
                folium.PolyLine(
                    locations=coord,
                    smooth_factor=1,
                    color=MAP_TRACK_COL,
                    weight=MAP_TRACK_LW
                    #,dash_array[4,4,1,4]; (length,gap,length,gap,..)
                ).add_to(m)
                x,y = coord[-1]
                folium.CircleMarker(
                    location=[x, y],
                    radius=MAP_LP_MS,
                    color=MAP_LP_COL,
                    fill_color =MAP_LP_COL,
                    weight=2,
                    fill=True,
                    fill_opacity=0.2,
                    opacity=1,
                ).add_to(m)
            else:
                HeatMap(
                    coord,
                    radius=3,
                    blur=3,
                    min_opacity=0.1,
                    max_zoom=18
                ).add_to(m)
        elif trk1_vis:
            coord = [[x,y] for x,y,_ in allTrack]
            HeatMap(
                coord,
                radius=3,
                blur=3,
                min_opacity=0.1,
                max_zoom=18
            ).add_to(m)

        m.save(SHOW_MAP_HTML)
        url = (
            f"http://127.0.0.1:{self.http_port}/{self.html_path.name}"
        )
        webbrowser.open(url)


    def startHttpServer(self):
        directory = str(self.html_path.parent)
        port = find_free_port()

        class Handler(http.server.SimpleHTTPRequestHandler):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, directory=directory, **kwargs)

        self.http_server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", port),
            Handler
        )
        self.http_port = port
        self.http_thread = threading.Thread(
            target=self.http_server.serve_forever,
            daemon=True
        )
        self.http_thread.start()


    # called automatically by closing GUI
    def closeEvent(self, event):	
        if self.http_server is not None:
            self.http_server.shutdown()
            self.http_server.server_close()
            self.http_server = None
        plt.close(self.fig)
        event.accept()


    # -------- callback functions for button events -------------------------

    def onShowMap(self,event):
        self.trigShowMap = True

    def onCheckTrack(self,event):
        self.trackEvent = event

    def onBtStart(self,event):
        self.trigStart = True

    def onBtStop(self,event):
        self.trigStop = True

    def onBtClose(self,event):
        self.trigClose = True

    def onBtHelp(self,event):
        url = (f"http://127.0.0.1:{self.http_port}/{HELP_HTML}")
        webbrowser.open(url)

    def onBtCopy(self,event):
        pyperclip.copy('%1.6f, %1.6f'%(self.geoMeanPosLat,self.geoMeanPosLon))

    def onBtSweep(self,event):
        self.trigSweep = True

    def onBtReset(self,event):
        self.resetStats = True
        self.mask['Copy'][0].set_visible(False)
        self.mask['meanPos'][0].set_text('')
        self.geoMeanPosLat = 0
        self.geoMeanPosLon = 0

    def onKeypress(self,event):
        sys.stdout.flush()
        tbHeight = self.mask['height'][1]
        if tbHeight.capturekeystrokes:
            return

        if event.key in ['s','S']:
            self.onBtSweep(event)
        elif event.key in ['enter'] and self.mask['Start'][1].active:
            self.onBtStart(event)
        elif event.key in ['r','R']:
            self.onBtReset(event)
        elif event.key in ['o','O'] and self.mask['Options'][1].active:
            self.onBtOptions(event)
        elif event.key in ['escape'] and self.mask['Stop'][1].active:
            self.onBtStop(event)
        elif event.key in ['q','Q','ctrl+q','cmd+q'] and self.mask['Close'][1].active:
            self.onBtClose(event)
        elif event.key in ['m','M']:
            self.trigShowMap = True
        elif event.key in ['h','H']:
            self.onBtHelp(event)
        elif event.key in ['c','C']:
            self.onBtCopy(event)
        elif event.key == '+':
            self.zoom = 0.5
        elif event.key == '-':
            self.zoom = 2
        elif event.key in ['l','L']:
            btHeatM = self.mask['HeatM'][1]
            btHeatM.set_active(0)
        elif event.key in ['a','A']:
            btCheck = self.mask['check'][1]
            btCheck.set_active(0)
        elif event.key in ['1']:
            btCheck = self.mask['check'][1]
            btCheck.set_active(1)


# ---- modal window 'Options' ---------------

    def onBtOptions(self,event):

        def on_key(event):
            if event.key == 'enter':
                onBtOk(event)
            elif event.key == 'escape':
                onBtCancel(event)
            elif tbFile.capturekeystrokes:
                if event.key == 'ctrl+v' or event.key == 'cmd+v':
                    clipboard_text = pyperclip.paste()
                    new_text = tbFile.text + clipboard_text
                    tbFile.set_val(new_text)
                    fig_opt.canvas.draw_idle()
                elif event.key == 'ctrl+x' or event.key == 'cmd+x':
                    pyperclip.copy(tbFile.text)
                    tbFile.set_val('')
                    fig_opt.canvas.draw_idle()
                elif event.key == 'ctrl+d' or event.key == 'cmd+d':
                    tbFile.set_val('')
                    fig_opt.canvas.draw_idle()


        def rectError(rect,col):
            x,y,w,h = rect
            errRect = mpl.patches.Rectangle((x,y),w,h,linewidth=0.5,
                               transform=fig_opt.transFigure,
                               edgecolor=col, facecolor="none")
            fig_opt.patches.append(errRect)
            fig_opt.canvas.draw_idle()

        def onBtOk(event):
            ok = True
            params=self.params.copy()
            # set parameters according to selected options
            params['MIN_SAT'] = slSat.val[0]
            params['MAX_SAT'] = slSat.val[1]
            status = btSave.get_status()
            params['LOAD_EPHEM'] = status[0]
            params['SAVE_TRACK'] = status[1]
            params['SAVE_EVAL_RES'] = status[2]
            params['SAVE_PICKLE'] = status[3]
            params['EVAL_PICKLE'] = (rbData.value_selected=='Pickle data')
            params['LIVE_MEAS'] = (rbData.value_selected=='Live')
            params['SWEEP_INTERVAL'] = slSweepDT.val * 60
            params['PATH_IS_REL'] = btFilePath.get_status()[0]

            # sample rate of receiver
            
            params['RECEIVER'] = RTL_SDR if rbRecv.index_selected==0 \
                                 else AIRSPY
            if params['RECEIVER'] == RTL_SDR:
                params['SMP_CODE'] = RTL_SMP_RATES[rbSrRTL.index_selected]
            else:
                params['SMP_CODE'] = SPY_SMP_RATES[rbSrAS.index_selected]
            params['SMP_RATE'] = params['SMP_CODE'] * 1000
            params['NO_CODES'] = slFixTime.val

            # bin or pickle file
            filename = tbFile.text
            if params['PATH_IS_REL']:
                filename = normpath(join(params['DATA_PATH'],filename))
            fileOk = isfile(filename)
            if fileOk:
                params['BIN_DATA'] = basename(filename)
                params['BIN_PATH'] = join(normpath(dirname(filename)),'')
            ok =  fileOk or (rbData.value_selected=='Live')
            if ok:
                rectError(rect_File,'black')
            else:
                rectError(rect_File,'red')

            # Exclude Sat
            txt = tbSatExc.text
            try:
                lst = txt.split(',')
                prnLst = []
                if lst != ['']:
                    for s in lst:
                        prn = int(s)
                        if prn<1 or prn>32:
                            raise ValueError()
                        prnLst.append(prn)
                    prnLst.sort()
            except:
                ok = False
                rectError(rect_SatExc,'red')
            else:
                rectError(rect_SatExc,'black')
                params['EXCLUDE_SAT'] = prnLst

            # location area
            txt = tbLocArea.text
            try:
                a = txt.split(',')
                if len(a) != 2:
                    raise ValueError()
                lat = float(a[0])
                lon = float(a[1])
                if abs(lat)>=90 or abs(lon)>=180:
                    raise ValueError()
            except:
                ok = False
                rectError(rect_LocArea,'red')
            else:
                rectError(rect_LocArea,'black')
                params['OBS_AREA'] = (lat,lon)

            # skip data
            txt = tbSkipData.text
            try:
                h = float(txt)
                if h < 0:
                    raise ValueError()
            except:
                ok = False
                rectError(rect_SkipData,'red')
            else:
                rectError(rect_SkipData,'black')
                params['SKIP_DATA'] = h

            # frequency correction
            txt = tbFreqCorr.text
            try:
                h = int(txt)
                if h < -5 or h > 5:
                    raise ValueError()
            except:
                ok = False
                rectError(rect_FreqCorr,'red')
            else:
                rectError(rect_FreqCorr,'black')
                params['RTL_FREQ_CORR'] = h

            # measurement time
            txt = tbMeas.text
            try:
                h = int(txt)
                if h < 0:
                    raise ValueError()
            except:
                ok = False
                rectError(rect_Meas,'red')
            else:
                rectError(rect_Meas,'black')
                params['MEAS_TIME'] = h*60

            if ok:
                self.params = params.copy()
                plt.gcf().canvas.draw_idle()
                # add a delay before closing fig, otherwise
                # "AttributeError: 'FigureCanvasBase' object has no attribute"
                plt.pause(0.1)
                self.optSize = fig_opt.get_size_inches()
                plt.close(fig_opt)


        def onBtCancel(event):
            plt.gcf().canvas.draw_idle()
            plt.pause(0.1)
            self.optSize = fig_opt.get_size_inches()
            plt.close(fig_opt)

        def onSat(val):
            min,max=val
            if min < 3:
                min = 3
                slSat.set_min(3)
            if max > 12:
                max = 12
                slSat.set_max(12)
            return (min,max)

        def onRecv(label):
            vis = (label=='RTL-SDR')
            self.mask['optSrRTL'][0].set_visible(vis)
            self.mask['optSrRTL'][1].active = vis
            self.mask['optSrAS'][0].set_visible(not vis)
            self.mask['optSrAS'][1].active = not vis
            fig_opt.canvas.draw_idle()


        figsize = np.array([5.75,5.90])
        if self.optSize is None:
            self.optSize = figsize
        with mpl.rc_context({'toolbar': 'None'}):
            fig_opt = plt.figure(figsize=self.optSize)
        fig_opt.patch.set_edgecolor(FIG_EDGE_COL)
        fig_opt.patch.set_linewidth(2)
        fig_opt.canvas.mpl_disconnect(
            fig_opt.canvas.manager.key_press_handler_id)
        win = fig_opt.canvas.manager.window
        main_win = self.fig.canvas.manager.window
        win.setParent(main_win, QtCore.Qt.WindowType.Dialog)
        win.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
        win.setWindowTitle("Options")
        geo = main_win.geometry()
        x = geo.x() + (geo.width()  - win.width())  // 2
        y = geo.y() + (geo.height() - win.height()) // 2
        win.move(x, y)
        self.mask['fig_opt'] = fig_opt
        fig_opt.canvas.mpl_connect('key_press_event', on_key)

        # numbers in inch; fontsize 10 pt = 0.14 inch (10/72)
        # screen 100 dpi (matplotlib)
        ws,hs = figsize
        rect_gbData    = np.array([0.25/ws,4.75/hs,2.20/ws,0.90/hs])
        rect_Data      = np.array([0.25/ws,4.75/hs,1.80/ws,0.90/hs])
        rect_gbRecv    = np.array([0.25/ws,3.55/hs,2.20/ws,1.00/hs])
        rect_Recv      = np.array([0.25/ws,3.80/hs,1.80/ws,0.70/hs])
        rect_FreqCorr  = np.array([1.70/ws,3.65/hs,0.30/ws,0.20/hs])
        rect_gbSmpRate = np.array([0.25/ws,2.65/hs,2.20/ws,0.70/hs])
        rect_gbMeas    = np.array([0.25/ws,1.70/hs,2.20/ws,0.75/hs])
        rect_Meas      = np.array([1.70/ws,2.10/hs,0.60/ws,0.20/hs])
        rect_SkipData  = np.array([1.70/ws,1.80/hs,0.60/ws,0.20/hs])

        rect_gbPos     = np.array([2.70/ws,3.00/hs,2.80/ws,2.65/hs])
        rect_fixTime   = np.array([3.65/ws,5.25/hs,1.20/ws,0.08/hs])
        rect_satRange  = np.array([3.65/ws,4.70/hs,1.20/ws,0.08/hs])
        rect_SweepDT   = np.array([3.65/ws,4.20/hs,1.20/ws,0.08/hs])
        rect_SatExc    = np.array([3.80/ws,3.60/hs,1.50/ws,0.25/hs])
        rect_LocArea   = np.array([3.80/ws,3.15/hs,1.50/ws,0.25/hs])

        rect_gbSave    = np.array([2.70/ws,1.70/hs,2.80/ws,1.10/hs])
        rect_Save      = np.array([2.70/ws,1.70/hs,2.80/ws,1.10/hs])

        rect_gbFiles   = np.array([0.25/ws,0.60/hs,5.25/ws,0.90/hs])
        rect_FilePath  = np.array([0.30/ws,1.10/hs,1.65/ws,0.30/hs])
        rect_File      = np.array([0.42/ws,0.75/hs,4.90/ws,0.28/hs])
        rect_Ok        = np.array([1.80/ws,0.16/hs,0.95/ws,0.28/hs])
        rect_Cancel    = np.array([3.25/ws,0.16/hs,0.95/ws,0.28/hs])

        # group box data
        frame,label = create_groupbox(fig_opt,rect_gbData,'Data')
        self.mask['gbData'] = (frame,label)

        # radio button acquisition mode
        if self.params['LIVE_MEAS']:
            actData = 0
        elif self.params['EVAL_PICKLE']:
            actData = 2
        else:
            actData = 1
        axData = fig_opt.add_axes(rect_Data)
        axData.set_frame_on(False)
        rbData = RadioButtons(axData,('Live','IQ data','Pickle data'),
                             active=actData)
        self.mask['optData'] = (axData,rbData)

        # group box receiver
        frame,label = create_groupbox(fig_opt,rect_gbRecv,'Receiver')
        self.mask['gbRecv'] = (frame,label)

        # radio button receiver
        axRecv = fig_opt.add_axes(rect_Recv)
        axRecv.set_frame_on(False)
        active = 0 if self.params['RECEIVER']==RTL_SDR else 1
        rbRecv = RadioButtons(axRecv,('RTL-SDR', 'Airspy'),active=active)
        rbRecv.on_clicked(onRecv)
        self.mask['optRecv'] = (axRecv,rbRecv)

        # text box freq correction (RTL-SDR)
        axFreqCorr = fig_opt.add_axes(rect_FreqCorr)
        tbFreqCorr = TextBox(axFreqCorr, 'Freq corr / ppm    ',
                           initial='%d'%(self.params['RTL_FREQ_CORR']),
                           textalignment='right')
        #tbFreqCorr.on_submit(onFreqCorr)
        self.mask['optFreqCorr'] = (axFreqCorr,tbFreqCorr)

        # group box sample rate
        frame,label = create_groupbox(fig_opt,rect_gbSmpRate,'Sample rate')
        self.mask['gbSmpRate'] = (frame,label)

        # Sample rates - two radio groups for two receivers
        act0,act1 = 0,0
        if self.params['RECEIVER'] == RTL_SDR:
            for i,r in enumerate(RTL_SMP_RATES):
                if self.params['SMP_CODE'] == r:
                    act0 = i
        else:
            for i,r in enumerate(SPY_SMP_RATES):
                if self.params['SMP_CODE'] == r:
                    act1 = i
        axSrRTL = fig_opt.add_axes(rect_gbSmpRate)
        srLst = ['%d kS/s'%(r) for r in RTL_SMP_RATES]
        layout = None if len(RTL_SMP_RATES)<3 else (2,2)
        rbSrRTL = RadioButtons(axSrRTL,srLst,layout=layout,active=act0)
        self.mask['optSrRTL'] = (axSrRTL,rbSrRTL)
        axSrAS = fig_opt.add_axes(rect_gbSmpRate)
        srLst = ['%d kS/s'%(r) for r in SPY_SMP_RATES]
        layout = None if len(SPY_SMP_RATES)<3 else (2,2)
        rbSrAS = RadioButtons(axSrAS,srLst,layout=layout,active=act1)
        self.mask['optSrAS'] = (axSrAS,rbSrAS)
        if rbRecv.index_selected==0:
            axSrAS.set_visible(False)
            rbSrAS.active = False
        else:
            axSrRTL.set_visible(False)
            rbSrRTL.active = False

        # group box tracking
        frame,label = create_groupbox(fig_opt,rect_gbMeas,'Time')
        self.mask['gbMeas'] = (frame,label)

        # text box meas time
        axMeas = fig_opt.add_axes(rect_Meas)
        tbMeas = TextBox(axMeas, 'Meas time / min   ',
                           initial=str(self.params['MEAS_TIME']//60),
                           textalignment='right')
        #tbMeas.on_submit(onMeas)
        self.mask['optMeas'] = (axMeas,tbMeas)

        # text box skipData
        axSkipData = fig_opt.add_axes(rect_SkipData)
        tbSkipData = TextBox(axSkipData, 'Skip first data / s  ',
                           initial=f"{self.params['SKIP_DATA']:1.1f}",
                           textalignment='right')
        #tbSkipData.on_submit(onSkipData)
        self.mask['optSkipData'] = (axSkipData,tbSkipData)

        # group box positioning
        frame,label = create_groupbox(fig_opt,rect_gbPos,'Positioning')
        self.mask['gbPos'] = (frame,label)

        # Slider for noCodes
        axFixTime = fig_opt.add_axes(rect_fixTime)
        slFixTime = Slider(axFixTime, 'Fixing   \ninterval  ',
                           valmin=5, valmax=53,
                           valinit=self.params['NO_CODES'],
                           valstep=[8,10,12,16,20,24,30,40,50],
                           valfmt=' %d ms',
                           orientation='horizontal',
                           initcolor='none')
        self.mask['fixTime'] = (axFixTime,slFixTime)

        # Range slider for MIN_SAT, MAX_SAT
        axSat = fig_opt.add_axes(rect_satRange)
        slSat = RangeSlider(axSat, 'Satellites  \nmin/max  ',
                    valmin=1, valmax=13,
                    valinit=(self.params['MIN_SAT'],self.params['MAX_SAT']),
                    valstep=1,valfmt=' %d',orientation='horizontal')
        slSat.on_changed(onSat)
        self.mask['satRange'] = (axSat,slSat)

        # Slider for sweep interval
        axSweepDT = fig_opt.add_axes(rect_SweepDT)
        slSweepDT = Slider(axSweepDT, 'Sat search  \ninterval  ',
                           valmin=0, valmax=15,
                           valinit=self.params['SWEEP_INTERVAL'] // 60,
                           valstep=1,
                           valfmt=' %d min',
                           orientation='horizontal',
                           initcolor='none')
        self.mask['SweepDT'] = (axSweepDT,slSweepDT)

        # text box satExc
        axSatExc = fig_opt.add_axes(rect_SatExc)
        strSatExc = ', '.join(map(str, self.params['EXCLUDE_SAT']))
        tbSatExc = TextBox(axSatExc, 'Exclude     \nsatellites    ',
                           initial=strSatExc,
                           textalignment='center')
        #tbSatExc.on_submit(onSatExc)
        self.mask['optSatExc'] = (axSatExc,tbSatExc)

        # text box locArea
        axLocArea = fig_opt.add_axes(rect_LocArea)
        coord = self.params['OBS_AREA']
        strLoc = '%1.1f, %1.1f'%(coord[0],coord[1])
        tbLocArea = TextBox(axLocArea, 'Observation  \nArea       ',
                           initial=strLoc,
                           textalignment='center')
        self.mask['optLocArea'] = (axLocArea,tbLocArea)

        # group box results
        frame,label = create_groupbox(fig_opt,rect_gbSave,'Input/Output')
        self.mask['gbSave'] = (frame,label)

        # check boxes results
        axSave = fig_opt.add_axes(rect_Save)
        axSave.set_axis_off()
        ckLabels = ['Load Ephemerides','Save GPS Track',
                    'Results as JSON file','Results as Pickle file']
        ckInit = [self.params['LOAD_EPHEM'],self.params['SAVE_TRACK'],
                  self.params['SAVE_EVAL_RES'],self.params['SAVE_PICKLE']]
        btSave = CheckButtons(axSave, ckLabels,ckInit)
        self.mask['optSave'] = (axSave,btSave)

        # group box files & folders
        frame,label = create_groupbox(fig_opt,rect_gbFiles,'IQ/Pickle file')
        self.mask['gbFiles'] = (frame,label)

        # check boxes results
        axFilePath = fig_opt.add_axes(rect_FilePath)
        axFilePath.set_axis_off()
        ckLabels = ['relative path to data folder']
        ckInit = [self.params['PATH_IS_REL']]
        btFilePath = CheckButtons(axFilePath,ckLabels,ckInit)
        self.mask['optFilePath'] = (axFilePath,btFilePath)

        # text box Filename
        if self.params['PATH_IS_REL']:
            binPath = relpath(self.params['BIN_PATH'],
                           start=self.params['DATA_PATH'])
        else:
            binPath = self.params['BIN_PATH']
        filename = join(binPath,self.params['BIN_DATA'])

        axFile = fig_opt.add_axes(rect_File)
        tbFile = TextBox(axFile, '', initial=filename,
                         textalignment='center')
        #tbPath.on_submit(self.onTbPath)
        self.mask['optFile'] = (axFile,tbFile)

        # buttons Ok & Cancel
        axOk = fig_opt.add_axes(rect_Ok)
        btOk = Button(axOk, 'Ok')
        btOk.on_clicked(onBtOk)
        axCancel = fig_opt.add_axes(rect_Cancel)
        btCancel = Button(axCancel, 'Cancel')
        btCancel.on_clicked(onBtCancel)
        self.mask['optOk'] = (axOk,btOk)
        self.mask['optCancel'] = (axCancel,btCancel)

        if (self.optSize != figsize).any():
            fig_opt.set_size_inches(self.optSize)

        fig_opt.show()

    # --- end of onOptions -----------


    def onTbHeight(self,txt):
        try:
            h = int(txt)
        except:
            h = 0
        self.txtHeight = str(h)

    def onConfHeight(self,event):
        self.confHeight = not self.confHeight

    def onHeatMap(self,event):
        self.heatMap = not self.heatMap

    def onZoomPlus(self,event):
        self.zoom = 0.5

    def onZoomMinus(self,event):
        self.zoom = 2


    #------ scaling of axes -------------

    def linScale(self,axmin,axmax):
        diff = axmax-axmin
        z = np.log10(diff)
        ex = int(np.floor(z))
        faktor = 10**ex
        z = diff / faktor + 0.01
        if  z >= 8.0:
            digit,scale = 0,2.0
        elif z >= 4.0:
            digit,scale = 0,1.0
        elif z >= 2.4:
            digit,scale = 1,0.5
        elif z >= 2.0:
            digit,scale = 1,0.4
        elif z >= 1.5:
            digit,scale = 2,0.25
        else:
            digit,scale = 1,0.2
        scale *= faktor
        digit = digit - ex if digit >= ex else 0
        z = -0.01 if axmin < 0 else 0.99
        tacmin = np.trunc(axmin / scale + z)
        z = -0.99 if axmax < 0 else 0.01
        tacmax = np.trunc(axmax / scale + z)
        ScaleVal = []
        nsv = int(tacmax - tacmin + 1)
        for i in range(nsv):
            sv = (tacmin + i) * scale
            ScaleVal.append(sv)

        return np.asarray(ScaleVal),digit


    def on_xlim_change(self,event_ax):
        xmin,xmax = self.axPos.get_xlim()
        if xmax-xmin > SCALE_THRES:
            xt,dec = self.linScale(xmin,xmax)
            xtl = np.round(xt/1000.0,dec+3)
            self.axPos.set_xticks(xt,xtl)
            self.axPos.set_xlabel('Distance (East) / km')
        else:
            xt,dec = self.linScale(xmin,xmax)
            xtl = np.int32(xt) if dec == 0 else np.round(xt,dec)
            self.axPos.set_xticks(xt,xtl)
            self.axPos.set_xlabel('Distance (East) / m')

        self.mapZoom = self.calcMapZoom(xmax-xmin)


    def on_ylim_change(self,event_ax):
        ymin,ymax = self.axPos.get_ylim()
        if ymax-ymin > SCALE_THRES:
            yt,dec = self.linScale(ymin,ymax)
            ytl = np.round(yt/1000.0,dec+3)
            self.axPos.set_yticks(yt,ytl)
            self.axPos.set_ylabel('Distance (North) / km')
        else:
            yt,dec = self.linScale(ymin,ymax)
            ytl = np.int32(yt) if dec == 0 else np.round(yt,dec)
            self.axPos.set_yticks(yt,ytl)
            self.axPos.set_ylabel('Distance (North) / m')


# ---- Helper ----------------------------------------------------------------


def create_groupbox(fig, rect, title,
                    linewidth=0.5,
                    edgecolor="black",
                    fontsize=10):

    x, y, width, height = rect

    frame = Rectangle(
        (x, y),
        width,
        height,
        transform=fig.transFigure,
        fill=False,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=1
    )
    fig.patches.append(frame)
    facecolor = fig.get_facecolor()
    label = fig.text(
        x + 0.02,
        y + height,
        title,
        transform=fig.transFigure,
        ha="left",
        va="center",
        fontsize=fontsize,
        backgroundcolor=facecolor,
        zorder=2
    )

    return frame, label
