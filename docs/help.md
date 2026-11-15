---
title: Help on GPS-SDR-Receiver
author: Andreas Naber
date: 2026-11-15
toc-title: Table of Contents
header-includes: |
  <style>
    body {
          line-height: 1.4;
          max-width: 50em;
          padding: 1em;
        }
    li { margin-bottom: 0.3em; }    
    th, td { padding: 0.1em 1.5em; }
    #TOC li {
      margin-bottom: 0.1em;
    }    
  </style>
---

## How to run the program
The program consists of two largely independent scripts. The first script, *gpsrecv.py*, receives and decodes the satellite signals. The results are serialized as *pickle* data and sent to the second script, *gpseval.py*, via the network interface (*UDP* protocol). *gpseval.py* analyzes the data and displays the results in a graphical user interface (GUI). Normally, both scripts are started together with

```
python gpssdr.py [-h] [-p parameter-file]
```

Without arguments, *gpseval.py* loads the default parameter file *data/params.json*, which contains the settings made in *Options* during the previous run. An alternative parameter file can be specified with the command-line argument "-p". After initialization, *gpsrecv.py* waits for input from *gpseval.py*.

In an advanced setup, *gpsrecv.py* and *gpseval.py* can be run on different computers:
  
```
python src/gpsrecv.py [-h] [-ip IP-address]         # 1st computer
```

```
python src/gpseval.py [-h] [-p parameter-file]      # 2nd computer
```

The IP address of the 2nd computer must be passed to *gpsrecv.py* as a command-line argument; otherwise *gpsrecv.py* does not know where to send the data.

*Note:* Not all application parameters can be set in *Options*. To check and change these parameters, edit the file *params.json* in a text editor. For example, it might be necessary to change the default UDP ports because they are already in use by another application.  

## Visualization and GUI

The GUI is divided into four areas:  

1. A text field shows satellite information: signal and correlation amplitude (both as SNR), doppler frequency, time of week (TOW), subframe ID and the status of the ephemeris table. An asterisk ('*') marks satellites that currently contribute to the position fix.
2. A second text field displays the mean position in Earth-centered, Earth-fixed (ECEF) and geographic coordinates (MEAN), as well as the standard deviation (SD) and the standard error of the mean (SD of MEAN). It also reports skipped data, outliers and phase errors.
3. A track of the receiver's mean position in local coordinates, averaged over one second, is displayed as a line plot (red). Optionally, a point cloud (blue) of all calculated position fixes can be overlaid.
4. A second plot shows the current and past satellite positions as seen from the receiver in a polar diagram (elevation and azimuth angle).

The user interacts with the program via buttons and keyboard shortcuts (see *Shortcuts* below). The following actions are available:

  - *Start*: Start a new measurement using the parameters set in *Options*.
  - *Stop*: Stop the current measurement.
  - *Sat search*: Search for new satellites (removing inactive and unhealthy satellites).
  - *Reset track*: Reset the statistics and delete the track in the plot. The results and the track saved when the program exits are not affected.
  - *Options*: Open a new window in which the measurement parameters can be changed. The parameters are saved in *params.json* when the program is quit.
  - *Height*: If known, the height above the WGS84 ellipsoid can be entered and activated as an additional constraint for positioning.
  - *Show on Map*: Display the track on a map (OpenStreetMap) in a web browser. An internet connection is required to generate the map. If *Line (1s)* is checked, the calculated positions are connected by a line; otherwise, a heat map of the positions is created.
  - *Help*: Display this help file in a browser.
  - *Quit*: Close the application.
  - *Navigation toolbar*: The tools can be used to adjust the plot view (e.g. zoom and pan).
  
## Shortcuts

Instead of clicking with the mouse, the following keys can be used:

| Button | Shortcut |
| --- | --- |
| Start | enter |
| Stop | esc |
| Sat search | s, S |
| Reset track | r, R |
| Options | o, O |
| Help | h, H |
| Copy | c, C |
| Quit | q, Q, ctrl-q |
| Show on Map | m, M |
| + | + |
|  -​  |  -​  |
| Toggle 'Line (1s)' | l, L |
| Toggle 'all' | a, A |
| Toggle '1s' | 1 | 

## Options

### Data
Different data sources can be used for evaluating the GPS signals. The data can be acquired in real time by a receiver (*Live* mode), loaded from a file containing receiver data (*IQ data*), or taken from *pickle data* saved by *gpsrecv.py*. 

#### Live
Position fixing using real-time data from a connected receiver is the normal case. For this, a receiver and a sample rate must be selected in *Options*. 
If the receiver is not detected when the measurement is started, check that the required libraries are installed (see README.md).

#### IQ data
Instead of processing the data stream in real time, a receiver recording made previously with a separate program can be processed. The IQ data contain the digitized signals of all satellites visible during the recording period. Accordingly, the file size can easily grow to many gigabytes within just a few minutes (for the Airspy at 2500 kS/s, the data rate is 10 MB/s). One advantage of this method is that the data can be analyzed in depth using different settings. 

For the evaluation, the same sample rate as used for the data acquisition must be set in *Options*.

#### Pickle data
The script *gpsrecv.py* analyzes the IQ data and generates information on the satellite orbits and the reception times of their signals (code phases). In *Live* mode, this output is sent as pickle packets to *gpseval.py* via the UDP interface for further processing. Alternatively or additionally, it can be saved to a data file so that the evaluation can also be performed later. 

Like the original IQ data, it can thus be used for later analysis. However, an important advantage of pickle data over IQ data is that the data rate to be stored is much lower (approx. 26 kB/s for a fixing interval of 10 ms), and the subsequent evaluation with *gpseval.py* is considerably faster.

For the evaluation in *Pickle data* mode, the receiver, sample rate and fixing interval must match the settings used by *gpsrecv.py* when generating the pickle file.

### Receiver and Sample Rate
An RTL-SDR or an Airspy R2 can be used as a receiver for the GPS signals. In both cases, the tuner chip is a Rafael Micro R820T2. Because of its limited sensitivity at the very low signal levels of GPS signals, an active antenna (30 dB gain) is required. 

Various sample rates can be set for digitizing the analog signal. The RTL-SDR produces 2 × 1 byte per sample (IQ8) with 8-bit ADC resolution per component; the Airspy produces 2 × 2 bytes per sample (IQ16) with 12-bit ADC resolution.

Thanks to its higher sample rate, the Airspy provides better temporal resolution of the GPS timing signals and thus improved positioning; however, a correspondingly powerful computer is required. 

#### RTL-SDR
For the RTL-SDR, sample rates of 2048 kS/s (4.096 MB/s) and 2304 kS/s (4.608 MB/s) are permitted. It is also usually necessary to correct the frequency offset of the individual receiver (error of the reference oscillator), which is typically between −2 ppm and +2 ppm. 

#### Airspy R2
The Airspy R2 supports sample rates of 2500 kS/s (10 MB/s) and 10000 kS/s (40 MB/s). An Airspy Mini may also be usable, but the author has not been able to test it. To try it, the supported sample rates of the Airspy must be adapted in the file *gpsglob.py*.

### Time 
- *Measurement time*: For an unattended real-time measurement in *Live* mode, the measurement duration is set here in minutes. Zero means unlimited measurement time.  
- *Skip first data*: The first measurement data can be skipped, e.g. to avoid initial receiver drift. This setting can also be used to restrict the data range when evaluating saved IQ data. 

### IQ / Pickle file
If *IQ data* or *Pickle data* mode is used, the name of the corresponding data file must be entered here. The path to the file can be given relative to the data folder if the corresponding checkbox is ticked. The textbox can be cleared with `ctrl+d` and the clipboard shortcuts `ctrl+x` and `ctrl+v` can be used.

### Positioning

#### Fixing Interval
The fixing interval determines the time interval at which the receiver's position is updated. Possible values in milliseconds are DT = 8, 10, 12, 16, 20, 24, 30, 40, 50. The advantage of small values is, in particular, that the one-second mean becomes more accurate. However, the computational load increases accordingly, so smaller DT values require a more powerful computer. If the computer is overloaded, the number of errors increases and the number of successful position fixes decreases. 

#### Satellites min/max
To reduce the computational load, the maximum number of satellites used can be decreased. From the visible satellites, those with the best signal-to-noise ratio (SNR) are then selected. However, this is not always the best choice (see *Exclude satellites*). With fewer than five or six satellites, the positioning accuracy can degrade significantly. 

In general, at least four satellites are required for a fix; three are sufficient, however, if the current height is known and is used as an additional constraint. The minimum number can be increased if temporarily inaccurate position fixes are to be avoided.  

#### Sat search interval
If the receiver is moving, e.g. in a vehicle, the satellites currently visible in the sky may change frequently. In this case, it can be useful to update the set of used satellites at regular intervals (doppler frequency sweep). The interval is given in minutes; Zero deactivates a regular search.

The global search for visible satellites interrupts the continuous tracking and reading of the signals for only a fraction of a second; however, it disrupts the readout of satellite data (subframes), which requires uninterrupted decoding for at least 6 s. Thus, if the ephemerides are not yet complete, the search interval should be set to more than one minute.

#### Exclude satellites
A comma-separated list of satellites (PRN) to be excluded from positioning can be entered here. These can be, e.g., satellites that flag themselves as unhealthy in their broadcast navigation message and are therefore unsuitable for positioning. Decoding them would only add unnecessary computational load. 

One can also deliberately exclude satellites that do not improve, or may even degrade, the positioning precision. As a general rule, satellites should be selected that are widely spread across the sky (good satellite geometry, i.e. low dilution of precision, DOP) but not too close to the horizon (elevation > 10°–15°). The polar plot of the satellite positions as seen from the receiver's current location can be used to select suitable satellites. 

An automatic selection of the best satellites is not yet implemented in the current version of the program.

#### Observation area
The latitude and longitude of the area in which the receiver is located can be entered here (an accuracy better than 0.1° is not required). This makes it possible to display the positions of detected satellites in the polar plot before the exact receiver position has been determined. 
This information also supports the position calculation, which, when only a few satellites are available, does not always find the correct solution because of ambiguity.    

### Input / Output

The following options can be selected by ticking the checkboxes:

- *Load Ephemerides*: The previously determined satellite orbit data (ephemerides) are loaded from *data/ephems.json* and reused. This is particularly useful for real-time measurements that follow each other directly. If the time difference to the current time exceeds 2 hours, the outdated ephemerides are discarded. 
- *Save GPS Track*: The positions averaged over one second are saved as a track in a GPX file in the folder *data*. The track can be viewed or processed further with suitable software.
- *Results as JSON file*: At the end of a measurement, all data generated by *gpseval.py* are saved as JSON files in the folder *data* (subframes, satellite data, position fixes, C/A code phases, outliers). These can be used for further analysis or to help with debugging in case of errors.  
- *Results as Pickle file*: The pickle data generated by *gpsrecv.py* are saved in the folder *data* and can be used to compute the GPS track with different parameters (cf. *Options: Data / Pickle data*).  
