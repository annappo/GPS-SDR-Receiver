# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-11-05

Besides numerous minor improvements and bug fixes that are not listed here, this release introduces major changes to supported receivers, functionality, the user interface, and position calculation.

### Added

#### Receivers
- Support for the Airspy R2 as an alternative to the RTL-SDR for receiving GPS signals.
- Python wrapper for the Airspy library `libairspy`.
- Selectable sample rates: 2048 and 2400 kS/s for the RTL-SDR; 2500 and 10000 kS/s for the Airspy R2.

#### Functionality
- Multiple measurements with different parameters can now be run in succession without restarting `gpseval.py`. After startup, and again after each measurement, `gpsrecv.py` waits for commands.
- On startup, `gpssdr.py` reads the most recently used measurement parameters from `data/params.json`.
- Command line argument `-p` for `gpsrecv.py` to specify a parameter file other than the default.
- Command line argument `-ip` for `gpsrecv.py` to specify the IP address of `gpseval.py`, so that both can run on different computers.
- Local web server that serves the track to a Leaflet/OpenStreetMap view in the browser.

#### GUI
- New *Options* menu in`gpseval.py` for selecting and changing all relevant measurement parameters. Parameters are transferred to `gpsrecv.py` with the *Start* button, which begins the measurement.
- Displayed amplitude and correlation maximum are averaged for each satellite signal.
- Button to copy the current receiver position to the clipboard.
- Satellite positions can be plotted before the first receiver position is fixed.
- Plots of satellite positions are updated when the receiver position changes significantly.
- Heatmap of all calculated positions on a Leaflet/OpenStreetMap (requires an internet connection).
- Help page for the program and its parameters, displayed in the web browser.

#### Positioning
- Periodic satellite search at a configurable interval (0 to 15 minutes).
- List of satellites (PRNs) to exclude from the position calculation.

### Changed
- Available position update intervals are now 8, 10, 12, 16, 20, 24, 30, 40, and 50 ms.
- Unhealthy satellites are now permanently marked as unhealthy in the GUI and are removed automatically.
- Satellite signal decoding was adapted to support the new sample rates.

### Removed
- Editing parameters in `gpsglob.py` is no longer necessary; use the *Options* menu instead.

### Fixed
- Referer error in browser when displaying the track on Leaflet/OpenStreetMap (resolved by the local web server).
