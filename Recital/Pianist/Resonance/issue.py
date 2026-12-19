"""Inspect a finished master with FFmpeg's EBU R128 filter."""
import subprocess
import re
from imageio_ffmpeg import get_ffmpeg_exe

COMMENT = ("Recital Pearl 88. Hybrid piano using transformed bitKlavier Grand data "
           "by Matthew Wang, Andrés Villalta, Jeffrey Gordon, Katie Chou, Christien Ayers "
           "and Daniel Trueman, Princeton Data Commons (CC BY 4.0). "
           "https://github.com/SherimaX/Music/blob/main/CREDITS.md")

def analyse(file):
    cmd=[get_ffmpeg_exe(),'-nostdin','-hide_banner','-nostats','-xerror','-i',str(file),'-map','0:a:0',
         '-af','ebur128=peak=true:framelog=verbose','-f','null','-']
    p=subprocess.run(cmd,capture_output=True,check=True)
    report=p.stderr.decode('utf8','replace').split('Summary:')[-1]
    def value(tag):
        return float(re.search(r'\b'+tag+r':\s*([-+\d.]+)',report).group(1))
    return dict(integrated_lufs=value('I'),range_lu=value('LRA'),true_peak_dbtp=value('Peak'))
