---
title: Help on GPS-SDR-Receiver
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

The program consists of two largely independent scripts. The first script, *gpsrecv.py*, receives and decodes the satellite signals. The results are serialized as *pickle* data and sent to the second script, *gpseval.py*, via the network interface (*UDP* protocol). The script *gpseval.py* analyzes the data and displays the results in a graphical user interface (GUI). 

For simplicity, both scripts are usually launched by a third script, *gpssdr.py*. This makes it possible to select an available *UDP* port for communication and to notify the *gpseval.py* and *gpsrecv.py* scripts via a command-line parameter. The startup script is called by

```
python gpssdr.py [-h] [--param <parameter-file>]
```

If no arguments are provided, *gpseval.py* loads the default parameter file *data/params.json*, which contains the settings specified under *Options* during the last run. The command-line argument `--param` can be used to specify a different parameter file. After initialization, *gpsrecv.py* waits for input from *gpseval.py*.   

As an alternative to the startup script, *gpseval.py* and *gpsrecv.py* can also be started manually by
  
```
python gpseval.py [-h] [--port <UDP-port>] [--param <parameter-file>] &
```

```
python gpsrecv.py [-h] [--port <UDP-port>] &
```

If the default UDP port is already in use, you can specify a free *UDP* port in the range 49152–65535. First, run *gpseval.py* to verify the availability of the port. 

**Note:** Not all application parameters can be set in *Options*. To change these parameters, edit the file *params.json* in a text editor.   

## GUI

The user interacts with the program via buttons and keyboard shortcuts (see *Shortcuts* below). The following actions are available:

  - *Start*: Start a new measurement using the parameters set in *Options*.
  - *Stop*: Stop the current measurement.
  - *Sat search*: Search for new satellites (removing inactive and unhealthy satellites).
  - *Reset track*: Reset the statistics and delete the track in the plot. The results and the track saved when the program exits are not affected.
  - *Options*: Open a window in which the measurement parameters can be changed. The parameters are saved in *params.json* when the program is closed.
  - *Height*: If known, the height above the Earth ellipsoid (WGS84) can be entered and activated as an additional constraint for position determination. Please note that this value is not identical to the height above mean sea level (MSL) that is commonly used.
  - *Show on Map*: Display the track on a map in a web browser (Leaflet/OpenStreetMap). An internet connection is required to generate the map. If *Line (1s)* is checked, the calculated one-second mean positions are connected by a line; otherwise, a heat map of the positions is generated, either for the mean positions (*1s* is checked) or for all estimated positions (*1s* is unchecked, *all* is checked).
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

Different data sources can be used for evaluating the GPS signals. The data can be acquired in real time by a connected receiver (*Live* mode), loaded from a file containing receiver data (*IQ data*), or taken from *pickle data* saved by *gpsrecv.py*. 

#### Live

Position fixing using real-time data from an SDR device is the normal case. A receiver and a sample rate must be selected in *Options*. 

If the receiver is not detected when the measurement is started, check to see if the required libraries are installed correctly (see README.md).

#### IQ data

Instead of processing the data stream in real time, a receiver recording made previously with the script *gpsbin.py* can be processed (see README.md). The IQ data contain the signals of all satellites visible during the recording period. Accordingly, the file size can easily grow to many gigabytes within just a few minutes (for the Airspy at 10000 kS/s, the data rate is 40 MB/s!). One advantage of this method is that the data can be analyzed in depth using different settings. 

For the evaluation, the same receiver and sample rate as used for the data acquisition must be set in *Options*.

#### Pickle data

The script *gpsrecv.py* analyzes the IQ data and generates information on the satellite orbits and the reception times of their signals (code phases). In *Live* mode, this is sent as pickle packets to *gpseval.py* via the UDP interface for further processing. Alternatively or additionally, the pickle data can be saved to a file. 

Like the original IQ data, the pickle file can be used for later analysis. An important advantage of the pickle data is that the data rate to be stored is much lower (approx. 26 kB/s for a fixing interval of 10 ms), and the subsequent evaluation with *gpseval.py* is considerably faster.

For the evaluation in *Pickle data* mode, the receiver, sample rate and fixing interval must match the settings used by *gpsrecv.py* when generating the pickle file.

### Receiver and sample rate

An RTL-SDR or an Airspy device can be used as a receiver for the GPS signals. Because of the limited sensitivity of the tuner chip at the very low levels of GPS signals, an active antenna (30 dB gain) is required. 

Various sample rates can be set for digitizing the analog signal. The RTL-SDR produces 2 × 1 byte per sample with 8-bit ADC resolution (IQ8); the Airspy produces 2 × 2 bytes per sample with 12-bit ADC resolution (IQ16). For USB transfer bit-packing can be used to reduce the data rate.  

Thanks to its higher sample rate, the Airspy provides better temporal resolution of the GPS timing signals and thus improved positioning; however, a correspondingly powerful computer is required. 

#### RTL-SDR

For the RTL-SDR, sample rates of 2048 kS/s (4.096 MB/s), 2304 kS/s (4.608 MB/s) and 2400 kS/s (4.8 MB/s) are permitted. It is also usually necessary to correct the frequency offset of the individual receiver, which is typically between −2 ppm and +2 ppm. 

#### Airspy

The Airspy R2 supports sample rates of 2500 kS/s (10 MB/s), 6000 kS/s (24 MB/s), and 10000 kS/s (30 MB/s with bit-packing). An Airspy Mini can be used if the supported sample rates in `SPY_SMP_RATES` in *gpsglob.py* are adjusted (3000, 6000, and 10000 kS/s).

### Time 

- *Measurement time*: For an unattended real-time measurement in *Live* mode, the measurement duration is set here in minutes. Zero means unlimited measurement time.  
- *Skip first data*: The first measurement data can be skipped, e.g. to avoid initial receiver drift. This setting can also be used to restrict the data range when evaluating saved IQ data. 

### IQ / Pickle file

If *IQ data* or *Pickle data* mode is used, the name of the corresponding data file must be entered here. The path to the file can be given relative to the data folder if the corresponding checkbox is ticked. The textbox can be cleared with `ctrl+d` and the clipboard shortcuts `ctrl+x` and `ctrl+v` for cut and paste can be used.

### Positioning

#### Fixing interval

The fixing interval determines the time interval at which the receiver's position is updated. Possible values in milliseconds are DT = 8, 10, 12, 16, 20, 24, 30, 40, 50. A smaller DT increases the number of position estimates and results in a more accurate one-second mean value. However, the computational load increases accordingly, requiring a more powerful computer. If the computer is overloaded, the error rate increases. 

#### Satellites min/max

To reduce the computational load, the maximum number of satellites used can be decreased. From the visible satellites, those with the best signal-to-noise ratio (SNR) are then selected. However, this is not always the best choice (see *Exclude satellites*). With fewer than five or six satellites, the positioning accuracy can degrade significantly. 

In general, at least four satellites are required for a fix; three are sufficient, however, if the current altitude is known and is used as an additional constraint (see *Height*).  Increasing the minimum number of satellites can help avoid less accurate position fixes.

#### Sat search interval

If the receiver is in motion — for example, in a vehicle — the number of visible satellites can often change due to buildings or terrain. In this case, it may be helpful to update the set of used satellites at regular intervals (Doppler sweep). The interval is specified in minutes; Zero deactivates a regular search.

The global search for visible satellites interrupts the continuous tracking and reading of the signals for only a fraction of a second; however, it disrupts the readout of satellite data (subframes), which requires uninterrupted decoding for at least 6 s. Thus, if the ephemerides are not yet complete, the search interval should be set to more than one minute.

#### Exclude satellites

A comma-separated list of satellites (PRN) can be specified to exclude them from decoding and evaluation. These could be, for example, satellites that have marked themselves as faulty and therefore cannot contribute to position fixing. Decoding them would only cause an unnecessary computational load.

One can also deliberately exclude satellites that do not improve, or may even degrade, the positioning precision. As a general rule, satellites should be selected that are widely spread across the sky (good satellite geometry, i.e. low dilution of precision, DOP) but not too close to the horizon (elevation > 10°–15°). The polar plot of the satellite positions as seen from the receiver's current location can be used to select suitable satellites. 

An automatic selection of the best satellites is not yet implemented in the current version of the program.

#### Observation area

The latitude and longitude of the area in which the receiver is located can be entered here (an accuracy better than 0.1° is not required). This makes it possible to display the positions of detected satellites in the polar plot before the receiver position has been determined with a first fix.
 
This additional information also provides a good initial estimate for a reliable position calculation.

### Input / Output

The following options can be selected:

- *Load Ephemerides*: The previously determined satellite orbit data (ephemerides) are loaded from *data/ephem.json* and reused. This is particularly useful for real-time measurements that follow each other directly. If the time difference to the current time exceeds 2 hours, the outdated ephemerides are discarded. 
- *Save GPS Track*: The positions averaged over one second are saved as a track in a GPX file in the folder *data*. The track can be viewed or processed further with suitable software.
- *Results as JSON files*: At the end of a measurement, all data generated by *gpseval.py* are saved as JSON files in the folder *data* (subframes, satellite data, position fixes, C/A code phases, outliers). These can be used for further analysis.  
- *Results as Pickle file*: The pickle data generated by *gpsrecv.py* are saved in the folder *data* and can help to optimize the GPS track using different parameters (cf. *Options: Data / Pickle data*).  
