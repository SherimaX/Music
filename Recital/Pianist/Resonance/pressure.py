"""Accumulate independent bridge forces before the inverse transforms.

Overlap-add with a common partition size. A completely silent input block
costs no FFT. Never omit a partially decayed block, or the response of a
previous one. No parallel FFTs, audio devices or accelerators are required.
"""
import numpy as np
from scipy import fft


class Pressure:
    def __init__(self,length,board,projection=None):
        self.board,self.projection = board,projection
        self.length = length
        self.hop = 65536
        n = board.ir.shape[-1]
        if projection is not None:
            n = max(n,projection.ir.shape[-1])
        self.nfft = fft.next_fast_len(self.hop+n-1,real=True)
        # Lazy allocation is also convenient for short, separated tests.
        self.spectra = {}
        self.count = 0

    def add(self,key,bus,wave,front=False,side=False,pull=False):
        if int(side)+int(front)+int(pull)>1:
            raise ValueError('One force per acoustic port')
        kind = 'pull_ir' if pull else ('side_ir' if side else ('front_ir' if front else 'ir'))
        b = getattr(self.board,kind)
        response = b[key-21,None,:]
        channels = [bus]
        if self.projection is not None:
            p = getattr(self.projection,kind)
            response = np.vstack((response,p[key-21]))
            channels.extend((4,5))
        filt = fft.rfft(response.astype('f',copy=False),self.nfft)
        tmp = np.empty_like(filt[0])
        for start in range(0,len(wave),self.hop):
            x = wave[start:start+self.hop]
            if not x.any():
                continue
            self.count += 1
            z = fft.rfft(x.astype('f'),self.nfft)
            for b,h in zip(channels,filt):
                i = (b,start)
                if i in self.spectra:
                    self.spectra[i] += np.multiply(z,h,out=tmp)
                else:
                    self.spectra[i] = z*h

    def finish(self,buses,direction):
        for b,start in sorted(self.spectra):
            dst = buses[b] if b<4 else direction[:,b-4]
            stop = min(self.length,start+self.nfft)
            x = fft.irfft(self.spectra.pop((b,start)),self.nfft)
            dst[start:stop] += x[:stop-start]
