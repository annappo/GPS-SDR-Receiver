# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-11-25

Besides numerous minor improvements and bug fixes that are not listed here, this release introduces major changes to supported receivers, functionality, the user interface, and position calculation.

### Added

#### Receivers
- Support for Airspy SDRs as receiver for GPS signals.
- Python wrapper for the Airspy library `libairspy`.
- Selectable sample rates: 2048, 2304 and 2400 kS/s for the RTL-SDR; 2500, 6000 and 10000 kS/s for the Airspy R2; 3000, 6000 and 10000 kS/s for the Airspy Mini. 

#### Functionality
- Multiple measurements with different parameters can be run without restarting the program `gpseval.py`. After startup, and again after each measurement, `gpsrecv.py` waits for commands.
- On startup, `gpseval.py` reads the most recently used parameters from `data/params.json`. The command line argument `-param` can be used to specify a parameter file other than the default.
- Command line argument `--port` for `gpsrecv.py` and `gpseval.py` to specify the UDP port for communication. The startup script `gpssdr.py` finds a free port and passes it to the scripts.
- Local web server that serves the track to a Leaflet/OpenStreetMap view in the browser.

#### GUI
- New *Options* menu in`gpseval.py` for selecting and changing all relevant measurement parameters. Parameters are transferred to `gpsrecv.py` with the *Start* button, which begins the measurement.
- Displayed amplitude and correlation maximum are averaged for each satellite signal.
- Button to copy the current receiver position to the clipboard.
- Satellite positions can be plotted before the first receiver position is fixed.
- Polar plot of satellite positions are updated when the receiver position changes significantly.
- Heatmap of all calculated positions on a Leaflet/OpenStreetMap (requires an internet connection).
- Help page for the program and its parameters, displayed in the web browser.

#### Positioning
- Periodic satellite search at a configurable interval (0 to 15 minutes).
- List of satellites (PRNs) to exclude from the position calculation.

### Changed
- Available position update intervals are 8, 10, 12, 16, 20, 24, 30, 40, and 50 ms.
- Unhealthy satellites are permanently marked as unhealthy in the GUI and are removed automatically.
- Satellite signal decoding was adapted to support the new sample rates.
- Improved use of ephemerides and information saved in ephems.json.
- Confine search for satellites by time instead of number of iterations `IT_SWEEP`and `IT_SWEEP_ALL`.

### Removed
- Use of jupyter notebook `gpseval.ipynb` instead of `gpseval.py` is no longer supported.
- Editing parameters in `gpsglob.py` is no longer necessary; use the *Options* menu instead.
- The parameters `IT_SWEEP` and `IT_SWEEP_ALL` are no longer needed and were removed. 

### Fixed
- Referer error when displaying the track on OpenStreetMap (resolved by the local web server).
- Timestamp for calculated positions included the timezone (now UTC).
- PRN 01 was missing in the list of available GPS satellites.
