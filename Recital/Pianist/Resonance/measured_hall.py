"""Feed the calibrated note and action lanes to the native room convolution."""
from pathlib import Path
import sys


def player(bank, music, workers=1, chunk=32768, packet=28):
    practice = Path(music) / "piano_benchmark" / "practice"
    if str(practice) not in sys.path:
        sys.path.insert(0, str(practice))
    import acoustics

    class Stage(acoustics.Hall):
        def __init__(self, workers, n, packet):
            self.bank = bank
            super().__init__(workers=workers, n=n, packet=packet)

    return Stage(workers=workers, n=chunk, packet=packet)
