import os
import sys
import subprocess
import argparse
from src.gpsglob import SRC_PATH

parser = argparse.ArgumentParser()
parser.add_argument("-p", type=str, help="path to parameter file (JSON)")

args = parser.parse_args()

if args.p is not None and not os.path.isfile(args.p):
    print(f"Error: File '{args.p}' not found\n")
    exit(1)

gpseval = os.path.join(SRC_PATH,'gpseval.py')
sub_eval = subprocess.Popen([sys.executable,gpseval] + sys.argv[1:])
print()
print(f'GPS evaluation started (PID {sub_eval.pid})')

gpsrecv = os.path.join(SRC_PATH,'gpsrecv.py')
sub_recv = subprocess.Popen([sys.executable,gpsrecv])
print(f'GPS receiver started (PID {sub_recv.pid})')
