#!/usr/bin/env python3
"""Sample GPU0 + RAM every 5s while the flag file exists."""
import os, subprocess, time

FLAG = "/mnt/hp-ex900/volta/.bench-monitor.flag"
LOG = "/mnt/hp-ex900/volta/bench-monitor.log"

def main():
    with open(FLAG, "w") as fh:
        fh.write("1")
    out = open(LOG, "a")
    while os.path.exists(FLAG):
        ts = time.strftime("%H:%M:%S")
        g = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                            "--format=csv,noheader", "-i", "0"],
                           capture_output=True, text=True).stdout.strip()
        memline = subprocess.run(["free", "-g"], capture_output=True, text=True).stdout.split("\n")[1]
        out.write(ts + " gpu0=[" + g + "] mem=[" + memline + "]\n")
        out.flush()
        time.sleep(5)

if __name__ == "__main__":
    main()