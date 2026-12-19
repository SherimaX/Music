"""Compute the one-way tangential microphone component behind the solver.
The normal force already contains all hammer, bridge and damper feedback.
Only completed blows are read. The linear response is carried across cells.
"""
from collections import deque
from copy import copy
from time import perf_counter
import numpy as np
import slip

class Rolling:
    def __init__(self,mic,take):
        self.shear=copy(mic)
        self.shear.jobs=0
        self.shear.tail={}
        self.shear.z={}
        self.take=take
        self.courses=[]
        self.buffers={}
        self.cache={}
        self.hits=0
        self.time=0.
        self.eligible=deque()
        self.gain=-take.voice.shear_drive
        if self.gain:
            for q in take.courses:
                if not q.g:continue
                # Same physical decision as slip.longitudinal. Some very
                # short strings have no axial modes in this passband.
                if slip.longitudinal(q.key,[],np.zeros(1),[],take.voice)is None:continue
                self.courses.append(q)
                self.shear.reset(q.key)
                self.cache[q.key]={}
    def segment(self,q,at,end):
        # Reassemble samples in their original order. Contact analysis
        # sees [t-432,t+576), normal pressure [t-480,t+624). The tangential
        # response has support less than 240 ms AFTER the last contact.
        # 0.26 s therefore covers every note that could reach this cell.
        sr=slip.SR
        assert sr==48000
        a,b=np.searchsorted(q.arrivals,[at-12480,end+432])
        if a==b:return None
        left=max(0,at-14400)
        right=min(self.shear.samples,end+2400)
        c,d=np.searchsorted(q.arrivals,[left-624,right+480])
        # At least 85 ms of lookahead is available unless the physical solve
        # is already finished. No access to a simultaneous unfinished strike.
        assert end==self.shear.samples or self.take.clock*48>=min(self.shear.samples,end+4080)
        normal=np.zeros(right-left)
        for t,f in zip(q.arrivals[c:d],q.forces[c:d]):
            i=max(left,int(t)-480)
            j=min(right,int(t)+624)
            if i<j:normal[i-left:j-left]+=f[i-t+480:j-t+480]
        g=[((int(t)-left)/sr,v,h) for t,(_,v,h)in zip(q.arrivals[a:b],q.g[a:b])]
        signal=slip.longitudinal(q.key,g,normal,q.stats[a:b],self.take.voice)
        return signal[at-left:end-left]*self.gain
    def empty(self,k,at,n):
        # Never gate a small response. Only reuse after an exact recurrence
        # of the *whole* overlap, IIR state, width and all-zero driving force.
        conv=self.shear
        if not conv.tail[k].any() and not conv.z[k].any():return None
        if n not in self.buffers:self.buffers[n]=np.zeros(n)*self.gain
        silence=self.buffers[n]
        if conv.tail[k].any():return conv.prepare(k,at,silence,True)
        state=(n,conv.z[k].tobytes(),conv.tail[k].tobytes())
        saved=self.cache[k].get(state)
        if saved is not None:
            p,f,end,overlap=saved
            conv.z[k]=end.copy()
            conv.tail[k][:]=overlap
            return k,at,p,f,True
        _,_,p,f=conv.prepare(k,at,silence,True)
        if len(self.cache[k])<4:self.cache[k][state]=(p,f,conv.z[k].copy(),conv.tail[k].copy())
        return k,at,p,f
    def write(self,at,end,pool,workers,ordered):
        start=perf_counter()
        def generate(q):
            signal=self.segment(q,at,end)
            if signal is None:return self.empty(q.key,at,end-at)
            return self.shear.prepare(q.key,at,signal,True)
        for item in ordered(pool,generate,self.courses,2*workers):
            if item is not None and len(item)==5:
                self.hits+=1
                item=item[:4]
            self.shear.add(item)
        self.time+=perf_counter()-start
    def receive(self,mic,pool,workers,ordered,batch,at,end):
        elapsed=mic.consume(pool,batch,workers)
        if self.eligible:
            a,b=self.eligible.popleft()
            self.write(a,b,pool,workers,ordered)
        self.eligible.append((at*48,end*48))
        return elapsed
    def finish(self,mic,pool,workers,ordered):
        while self.eligible:
            a,b=self.eligible.popleft()
            self.write(a,b,pool,workers,ordered)
        mic.jobs+=self.shear.jobs
