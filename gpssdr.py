#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2023-2026 Andreas Naber <annappo@web.de>
# SPDX-License-Identifier: GPL-3.0-only

import os
import sys
import subprocess
import argparse
from src.gpsglob import PORT_MIN,PORT_MAX,PORT_EVAL,SRC_PATH
import random
import socket
import time

def free_udp_port():
    port = PORT_EVAL
    while port<=PORT_MAX and port>=PORT_MIN:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                s.bind(("", port))
                return port
            except OSError:
                port += 1
                continue
                
    raise ValueError("error: no free UDP-Port found in given range")

parser = argparse.ArgumentParser()
parser.add_argument("--param", type=str,
                    help="path to parameter file (JSON)")

args = parser.parse_args()

try:
    if args.param is not None and not os.path.isfile(args.param):
        raise ValueError(f"error: File {args.param} not found\n")
    port = free_udp_port()
except Exception as e:
    print(e)
    exit(1)

gpseval = os.path.join(SRC_PATH,'gpseval.py')
sub_eval = subprocess.Popen([sys.executable,gpseval]+sys.argv[1:] \
                            + ["--port", str(port)])
print(f'\nGPS evaluation started (PID {sub_eval.pid})')

time.sleep(1)

gpsrecv = os.path.join(SRC_PATH,'gpsrecv.py')
sub_recv = subprocess.Popen([sys.executable,gpsrecv]+["--port", str(port)])
print(f'GPS receiver started (PID {sub_recv.pid})\n')
