# GPS-SDR-Receiver: Real-Time GPS Tracking Using a Software-Defined Radio

## Overview

GPS-SDR-Receiver is a Python program for real-time positioning that uses a low-cost RTL-SDR or Airspy device to receive the radio signals of GPS satellites (L1 band). The signals of the available satellites are digitized, transferred to a computer, and decoded in real time (*software-defined radio*). The geodetic coordinates of the receiver position are calculated, and the GPS track as well as information about the observed satellites are displayed and updated every second. The algorithms for decoding the GPS signals and computing the position fix were implemented from scratch to keep the code easy to understand and to minimize dependencies.

<div align="center">
  <figure>
    <img src="docs/cap_1.png" width="800"
         alt="Screenshot of the GPS-SDR-Receiver GUI during real-time tracking of a car journey, with the Options window, the track plot, and the polar satellite plot">
    <figcaption><em>Real-time tracking of a car journey in Karlsruhe, Germany
    (details: <a href="#user-interface">User Interface</a>)</em></figcaption>
  </figure>
</div>

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
    - [Libraries and System Settings](#libraries-and-system-settings)
        - [Linux](#linux)
        - [Windows](#windows)
        - [WSL](#wsl)
        - [macOS](#macos)    
    - [Program Code](#program-code)
- [Usage](#usage)
    - [Command Line](#command-line)
    - [User Interface](#user-interface)
    - [First Run](#first-run)
- [SDR Devices](#sdr-devices)
    - [RTL-SDR](#rtl-sdr)
    - [Airspy](#airspy)
    - [GPS Antenna](#gps-antenna)
    - [Performance](#performance)
- [Tips for Good Reception](#tips-for-good-reception)
- [Documentation](#documentation)
- [License](#license)

## Features

- Cross-platform (Windows, macOS, Linux)
- Real-time positioning with up to 12 satellites, using all available processor cores
- Support for RTL-SDR and Airspy receivers with selectable sample rates
- Position updates every 8–50 ms, depending on the performance of the computer
- Mean position calculated every second, with a standard deviation down to ~0.5 m depending on the receiver and the number of satellites used
- Graphical user interface (GUI) with an *Options* menu, a *Help* page, satellite information, live receiver position, and GPS track
- Track and *heat map* display on Leaflet/OpenStreetMap in a web browser (requires an internet connection)

> **What's new in 2.0:** Airspy device support, multiple GPS tracks without restarting, an *Options* menu replacing manual edits of measurement parameters in `gpsglob.py`, periodic satellite search, a *Help* page, and a *heat map* of all calculated positions.
> See the [Changelog](CHANGELOG.md) for the full list of changes.

## Requirements

GPS-SDR-Receiver requires Python 3.11 or higher. It has been successfully tested on Ubuntu 24.04, Windows 10 and 11, and macOS 15, 26, and 27.

To use the program, you need:

- an RTL-SDR or Airspy receiver and a GPS antenna (see [SDR Devices](#sdr-devices))
- the libraries and system settings for your receiver (see [Libraries and System Settings](#libraries-and-system-settings))
- the Python code and its dependencies (see [Program Code](#program-code))

If you do not have an SDR device yet, you can try out the program with the sample data provided in the `data` folder (see [First Run](#first-run)).

## Installation

### Libraries and System Settings

#### Linux

Depending on the Linux distribution and the pre-installed software, the RTL-SDR receiver may be claimed by the kernel's DVB-T drivers or may not be accessible for normal users. On *Debian* and *Ubuntu*, such problems can usually be avoided by installing the package `rtl-sdr`, which includes the library `librtlsdr`:

```bash
sudo apt install rtl-sdr
```

The package usually installs suitable *udev rules* and a blacklist that prevents the kernel's DVB-T drivers from claiming the RTL-SDR. Afterwards, unplug and re-plug the device (or reboot). If access is still denied, check that your user is a member of the group `plugdev`:

```bash
sudo usermod -aG plugdev $USER   # log out and in again afterwards
```

With the device plugged in, the command-line tool `rtl_test` can be used to check the installation.

Alternatively, copy the required [udev rules](https://gitea.osmocom.org/sdr/rtl-sdr/src/branch/master/rtl-sdr.rules) to `/etc/udev/rules.d/` and create the blacklist manually:

```bash
printf '\nblacklist dvb_usb_rtl28xxu\nblacklist rtl2832\nblacklist rtl2830\nblacklist e4000\n' | sudo tee -a /etc/modprobe.d/rtl_blacklist.conf
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Then unplug and re-plug the device or reboot.

*Airspy* receivers require two packages:

```bash
sudo apt install airspy libairspy0
```

With an *Airspy* device connected, the installation can be checked with `airspy_info`.

It is generally recommended to install the required Python modules in a virtual environment (see [Program Code](#program-code)). However, this is not always possible. On a Raspberry Pi, for example, it was necessary to install some of the modules through the package manager:

```bash
sudo apt install python3-<module-name>
```

Such *system site packages* can be used together with a virtual environment if this is specified when the environment is created (see [Program Code](#program-code)).

If your Linux distribution is using the Wayland display server (such as *Ubuntu*), you need to set an environment variable before starting *GPS-SDR-Receiver*, because it uses *Qt* for its GUI,

```bash
export QT_QPA_PLATFORM=wayland
```

Warnings that appear in the terminal window can be suppressed with:

```bash
export QT_LOGGING_RULES="qt.qpa.wayland.warning=false"
```

For future terminal sessions, you can add this to your shell's startup file (e.g., `~/.bashrc`). If this causes problems with other apps, remove or comment out the setting in your startup file, or run `unset QT_QPA_PLATFORM` in the terminal before launching the app.

#### Windows

On Windows, a WinUSB driver is required to access the RTL-SDR receiver. It can be installed with the [Zadig](https://zadig.akeo.ie/) software. Please read the [instructions](https://github.com/pbatard/libwdi/wiki/Zadig) carefully before installing. The [Quick Start Guide](https://www.rtl-sdr.com/rtl-sdr-quick-start-guide/) may also be helpful.

*Airspy* receivers require the libraries `airspy.dll`, `libusb-1.0.dll`, and `pthreadVC2.dll`, which are included in the [latest firmware release](https://github.com/airspy/airspyone_firmware/releases/tag/v1.0.0-rc10-6). Copy these files to the default folder `C:\Airspy` so that they are found by the wrapper `devlib.py`. If you prefer a different folder, adjust the parameter `DLL_DIR` once in `gpsglob.py`.

If Python is not yet installed on your system, you can obtain an installer from [python.org](https://www.python.org).

#### WSL

GPS-SDR-Receiver runs on Windows without problems, but on the author's system it ran almost twice as fast under the *Windows Subsystem for Linux* (WSL). The [installation of WSL](https://learn.microsoft.com/en-us/windows/wsl/install) and the required [access to USB devices](https://learn.microsoft.com/en-us/windows/wsl/connect-usb) are well documented and usually pose no difficulties. Several system settings of the Linux subsystem can be adjusted in Windows with the *WSL Settings* app.

On the author's system, using the Qt platform required additional libraries for the *xcb* plugin. They can be installed with:

```bash
sudo apt-get install '^libxcb.*-dev' libx11-xcb-dev libglu1-mesa-dev libxrender-dev libxi-dev libxkbcommon-dev libxkbcommon-x11-dev
```

For the installation of the receiver libraries and for further system settings, see [Linux](#linux).

#### macOS

Installation on macOS requires the *Xcode Command Line Tools* from Apple, which are installed in a terminal with:

```bash
xcode-select --install
```

To install software that is not available through the Apple App Store, use the package manager [Homebrew](https://brew.sh):

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

Python and the required receiver libraries are then installed with:

```bash
brew install python libusb airspy
```

For GPS-SDR-Receiver to work correctly on macOS, the maximum UDP datagram size must be increased (the default is 9216 bytes):

```bash
sudo sysctl -w net.inet.udp.maxdgram=65500
```

Note that this setting is not persistent and must be repeated after a reboot.

### Program Code

The files and folders of the project are organized as follows:

```text
GPS-SDR-Receiver/
├── gpssdr.py
├── gpsbin.py
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── cacodes.py
│   ├── devlib.py
│   ├── gpseval.py
│   ├── gpsglob.py
│   ├── gpslib.py
│   ├── gpsrecv.py
│   └── gpsui.py
├── docs/
│   ├── help.md
│   ├── cap_1.png
│   ├── cap_2.png
│   └── rtl_vs_spy.png
├── web/
│   └── help.html
├── data/
│   └── rtlsdr.iq8
├── README.md
├── CHANGELOG.md
└── LICENSE
```

Clone the repository,

```bash
git clone https://github.com/annappo/GPS-SDR-Receiver
```

or download the ZIP file and extract it, keeping the folder structure intact.

The following Python modules are required (see `requirements.txt`):

```text
pyrtlsdr[lib]    # Python interface to librtlsdr for RTL-SDR
numpy            # numerical computing
scipy            # scientific algorithms
gpxpy            # reading and writing the GPX track exchange format
matplotlib       # graphical user interface and plots
folium           # visualization of tracks on Leaflet/OpenStreetMap
PyQt5            # Python bindings for Qt 5
pyperclip        # clipboard functions (copy and paste)
```

It is recommended to install them in a virtual environment, such as *venv* or *conda*. With Python's built-in *venv* module, the setup is as follows:

```bash
python -m venv [--system-site-packages] <env-name>
```

Depending on your Python installation, you may have to replace `python` with an alias such as `py` or `python3`. The option `--system-site-packages` is required if you want to use modules that are already installed on the system by a package manager (see [Linux](#linux)). Activate the environment with

```bash
source <env-name>/bin/activate     # Linux and macOS
<env-name>\Scripts\activate        # Windows
```

and install all modules at once with

```bash
pip install -r requirements.txt
```

To install individual modules manually, use

```bash
pip install <module-name>
```

Remember to activate the environment each time before running GPS-SDR-Receiver. To deactivate it, run `deactivate`.

## Usage

### Command Line

The program GPS-SDR-Receiver consists of two largely independent parts. The script `gpsrecv.py` receives and decodes the satellite signals. The results are serialized with *pickle* and sent to the script `gpseval.py` via the network interface (UDP). The latter analyzes the data and displays the results in a graphical user interface (GUI). Both scripts are normally started together from a terminal window with

```bash
python gpssdr.py [-h] [--param <param-file>]
```

If no `<param-file>` is specified, the default file `data/params.json` is loaded; if it does not exist, default values from `gpsglob.py` are used. The parameters can be checked and changed in the *Options* menu of the GUI. A measurement is started by clicking `Start`. The parameters are saved to `params.json` when the app is closed.

Further command-line options are described in the [Help](docs/help.md).

Instead of analyzing the received data in real time and displaying it in the GUI, the receiver's IQ data can first be saved to the hard drive and analyzed later in GPS-SDR-Receiver. The `gpsbin.py` script can be used for this purpose. It is called with

```bash
python gpsbin.py [-h] -r <receiver> -s <sample-rate> [-c <freq-correction>] [-t <time>] [-f <path-to-file>] 
```

The parameters are explained by `python gpsbin.py -h`.

> [!NOTE]
> **Security note:** `gpsrecv.py` and `gpseval.py` exchange data as *pickle* objects via UDP. Unpickling data from an untrusted source can execute arbitrary code. For this reason, the communication is restricted to the loopback address `127.0.0.1`, so the data cannot be sent from or to other computers. 
>
> However, any program or user account on the same computer can still send data to the UDP port. Run GPS-SDR-Receiver only on a computer you trust, and do not modify the code to bind the socket to other addresses (e.g., `0.0.0.0` or a LAN address) unless you understand the risks.

### User Interface

The GUI is divided into four areas (see the screenshot below):

1. A text output shows satellite information: signal and correlation amplitude, Doppler frequency, time of week (TOW), subframe ID, and the status of the ephemeris table. An asterisk (`*`) indicates that a satellite currently contributes to the position fix.
2. A second text output shows the mean position in ECEF and geographic coordinates (MEAN) together with the standard deviation (SD) and the standard deviation of the mean (SD of MEAN). It also reports skipped data, outliers, least-squares fit failures, and phase errors.
3. A line plot (red) shows the track of the mean positions, averaged over one second, in local coordinates. Optionally, a point cloud (blue) of all individual positions can be overlaid.
4. A polar plot shows the current and past satellite positions (elevation and azimuth) from the receiver's point of view.

The user interacts with the program via buttons and keyboard shortcuts. The parameters for the next measurement are specified in the `Options` window.

**Screenshot**

<p align="center">
  <img src="docs/cap_2.png" width="800" alt="Screenshot of the GPS-SDR-Receiver GUI during real-time tracking of a car journey, with the Options window, the track plot, the polar satellite plot, and two map views">
</p>

The upper part of the screenshot shows the GUI during real-time tracking of a car journey in Karlsruhe, Germany. The `Options` window on the left shows the chosen parameters. The red line in the graph is the track of the measured mean positions and is updated every second. The polar plot shows the slowly changing positions of the satellites (labeled with their PRN codes) as seen from the receiver. The constantly updated PRN list reports the current tracking status. Of the 10 satellites in view, 9 are active, i.e., their ephemerides have been read successfully (`Ok`), and 8 currently contribute to the position fix (`*`). The signal of PRN07 is being improved by re-tuning to its Doppler frequency (sweep); however, the satellite is already close to the horizon and will soon be out of sight (see the polar plot). PRN18 has just been found, but its amplitude and correlation signal are not yet sufficient for decoding subframes. The signal strengths given for amplitude and correlation are relative to the mean noise amplitude (rms) and are therefore direct measures of the signal-to-noise ratio. The TOW and ID columns show whether a subframe (ID 1 to 5) was decoded within the past 6 seconds.

If an internet connection is available, the GPS track can be displayed on a map in a web browser at any time with the `Show on Map` button (see the lower part of the screenshot). This is a simple way to check the quality of the positioning. The map on the right shows the same track as the graph in the app. The map on the left shows a zoomed-in section at an intersection where the car stopped at a traffic light. Here, the track is not displayed as a line of mean positions but as a heat map of all calculated positions (about 100 per second): the position density is lowest for blue-gray and highest for red. This makes it easy to pinpoint the position of the waiting car with high accuracy.

A more detailed description of the user interface and of the parameters is given in the [Help](docs/help.md). While the app is running, the help can be opened in a web browser by clicking `Help`.

### First Run

For the first run of GPS-SDR-Receiver, activate the environment and start the program with

```bash
python gpssdr.py
```

Since the file `data/params.json` does not yet exists, default values are loaded from `gpsglob.py`. Based on these settings, the sample file `data/rtlsdr.iq8` will be analyzed when you click `Start`. If everything works, several subframes from 12 satellites are decoded and displayed. Because of GitHub's file size limit, however, the sample file is too small for a position fix. For this purpose, you can download a larger data file from [HiDrive Share](https://my.hidrive.com/share/ngox89fz9p). The sample data was recorded from an RTL-SDR (stream of IQ values, 2 × 8 bit; sample rate 2048 kSPS) and saved to a file with the Python script `gpsbin.py`.

For real-time measurements, connect an SDR device with an active antenna to a USB port. In *Options*, select your device (Airspy or RTL-SDR) and set the data acquisition mode to *Live*. Choose a sample rate and a fixing interval that match your computer's performance; a rate of 3000 kSPS or below with a 30 ms fixing interval should be sufficient even on slower systems. Finally, enter your rough geographic location in *Observation area* (latitude and longitude, in degrees), close *Options* by clicking `Ok`, then click `Start`.

## SDR Devices

Both supported receivers, RTL-SDR and Airspy, are well suited for receiving and digitizing GPS signals, although the RTL-SDR is considerably less expensive. Technically, they differ primarily in their maximum sampling rate and, consequently, in the accuracy of the position fix. The Airspy performs better in this respect (see [Performance](#performance)) but requires a more powerful computer for decoding.

### RTL-SDR

The RTL-SDR is a low-cost USB dongle originally developed for receiving radio and television broadcasts via DVB-T (Digital Video Broadcasting – Terrestrial). Although it was not designed for this purpose, it can also receive signals from GPS satellites. For general information and first steps, see [osmocom.org](https://osmocom.org/projects/rtl-sdr/wiki) or [rtl-sdr.com](https://www.rtl-sdr.com).

Three different RTL-SDR dongles were used to receive GPS signals, all with similar performance (signal-to-noise ratio): RTL-SDR Blog V3 and Nooelec NESDR SMArTee (both with an R820T2 tuner), and Nooelec NESDR SMArTee XTR (E4000 tuner). Their properties are:

**Properties**

- Tuner: Rafael Micro R820T2 or Elonics E4000
- ADC: 8 bit
- IQ sample: 2 × 8 bit
- Sample rates up to 2.4 MSPS
- Temperature-compensated low noise oscillator (TCXO); 1 ppm (Blog V3) or 0.5 ppm (Nooelec) 
- Manual frequency offset correction (typically between -2 and +2 ppm)
- 4.5 V bias tee; software-switchable (Blog V3) or always-on (Nooelec)

### Airspy

The supported devices, *Airspy R2* and *Airspy Mini*, receive the GPS signals via an R820T2 tuner. Compared to the RTL-SDR, they stand out for their better frequency stability and higher sample rates, which potentially allow a more accurate position fix. However, this also means a higher data rate and a greater computational load, and sampling at 12 bits instead of 8 bits increases the data rate further. Both Airspy models use the same drivers and libraries and differ mainly in bandwidth and supported sample rates.

**Common properties**

- Tuner: Rafael Micro R820T2 (or R860)
- ADC: 12 bit
- IQ sample: 2 × 16 bit
- 4.5 V software-switchable bias tee

**Airspy R2**

- 0.5 ppm high-precision TCXO, low-phase-noise clock
- Usable bandwidth: 9 MHz
- Sample rates: 2.5 MSPS and 10 MSPS (6 MSPS, 12 MSPS)

**Airspy Mini**

- 0.5 ppm high-precision TCXO
- Usable bandwidth: 5 MHz
- Sample rates: 3 MSPS and 6 MSPS (10 MSPS)

The sample rates in parentheses are unofficial and may only be available if the [most recent firmware](https://github.com/airspy/airspyone_firmware/releases/tag/v1.0.0-rc10-6) is installed on the device.

**Note:** The selectable sample rates in GPS-SDR-Receiver are preset for an *Airspy R2*. For an *Airspy Mini* you must adjust the values of `SPY_SMP_RATES` once in the `gpsglob.py` file in units of kSPS (1 MSPS = 1000 kSPS). 

### GPS Antenna

An active antenna with an integrated amplifier for the L1 band is required to receive the weak GPS signals. Such antennas are inexpensive and widely available. The required specifications are:

- Frequency range: 1575.42 MHz ± 3 MHz
- Gain: approx. 30 dB
- Power supply: 3–5 V
- Cable length: 1–3 m; SMA connector

### Performance

<p align="center">
  <img src="docs/rtl_vs_spy.png" width="8000" alt="Heat maps of the position estimates measured with an Airspy R2 and an RTL-SDR at the same location">
</p>

To compare their performance as GPS receivers, the coordinates of a fixed location were measured over a 5-minute period with both an Airspy R2 and an RTL-SDR. The sample rates were 10 MSPS for the Airspy R2 and 2.048 MSPS for the RTL-SDR. The fixing interval was 10 ms in both cases, and at least 10 satellites were required for a position fix (on average 75 estimates per second). The figure shows the histograms of all estimates as *heat maps*; the color represents the number of position estimates that fall into a 0.2 m × 0.2 m bin.

Presumably because of its higher bandwidth and sample rate, the Airspy is significantly more accurate than the RTL-SDR. The standard deviations along the principal axes of the elliptical Gaussian distribution of the Airspy histogram (1.6 m and 2.3 m) are only about 0.4 times those of the RTL-SDR. For the one-second mean positions of the GPS track, the Airspy achieves an uncertainty of approximately 0.4–0.6 m.

## Tips for Good Reception

Satellite signals are only received with a direct line of sight. Buildings can therefore impair reception, especially when satellites are close to the horizon.

It is also important to set the frequency offset of the RTL-SDR correctly. A frequency error of 1 ppm shifts the received Doppler frequencies by about 1575 Hz, so that some of them may fall outside the searched range of ±5 kHz. You can try different values and search for new satellites until you reach the maximum number. Comparing the number and PRN codes with a map of the currently visible GPS satellites can help with the calibration (see, e.g., the [Live World Map of Satellite Positions](https://in-the-sky.org/satmap_radar.php)).

## Documentation

For a description of the user interface and of all parameters, see the [Help](docs/help.md). The help text is also available as an [HTML file](web/help.html) and can be viewed in a web browser.

The basic program code of the [first release](https://github.com/annappo/GPS-SDR-Receiver/releases/tag/v1.0) of GPS-SDR-Receiver is documented in detail in an interactive tutorial (Jupyter notebook) on GitHub:

[https://github.com/annappo/GPS-Tutorial](https://github.com/annappo/GPS-Tutorial)

The tutorial is an introduction to satellite navigation. Its systematic, step-by-step approach to the fundamentals makes it well suited as accompanying material for introductory courses at colleges and universities. It focuses on developing Python code for measuring and decoding GPS data and also helps beginners install the software.

## License

See the [LICENSE](LICENSE) file.
