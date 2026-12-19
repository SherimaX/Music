"""A reusable acoustic piano for this project, without note recordings.

The file contains only modal data, calculated pressure responses, room taps
and settings. It avoids repeating the plate eigensolve and room tracing.
Playing still needs the project's string, crown and damper descriptions.
"""
from dataclasses import asdict,dataclass,replace
import hashlib
import json
from pathlib import Path

from grand import Grand,Voice,Timber,Room,SR
import numpy as np
from belly_modes import Construction
from pickup import Array,Pickup
from recital_hall import Air,RecitalHall
import ribbed
from ribbed import Aperture,Ribbed
from structure import Touch
from exchange import Coupling
from casting import Iron
from wavefield import Wave
import piano
import wires


@dataclass(frozen=True)
class Setup:
    voice: Voice
    timber: Timber
    room: Room
    air: Air
    build: Construction
    radiation: Aperture
    pair: Array
    touch: Touch
    sympathetic: float
    coupled: Coupling | None = None
    iron: Iron | None = None
    wave: Wave | None = None
    recoil: float | None = None  # fraction of vented wool in the direct head path

    @classmethod
    def read(cls,data):
        if not isinstance(data,dict):
            data = json.loads(data)
        types = (Voice,Timber,Room,Air,Construction,Aperture,Array,Touch)
        def restore(d):
            return {k:tuple(v) if isinstance(v,list) else v for k,v in d.items()}
        args = [T(**restore(data[n])) for T,n in
                zip(types,['voice','timber','room','air','build','radiation','pair','touch'])]
        net = data.get('coupled')
        iron = data.get('iron')
        wave = data.get('wave')
        return cls(*args,float(data['sympathetic']),None if net is None else Coupling(**net),
                   None if iron is None else Iron(**iron),
                   None if wave is None else Wave(**restore(wave)),data.get('recoil'))


def digest(extended=True):
    """Assets used by this study. No motion track or WAV is a dependency."""
    inputs = ['Art/Instrument/Stringing_I/Members.json','Validation/Assembly/UnaCorda.json',
              'Validation/Assembly/Wool.json','Validation/Assembly/Parts.csv','Geometry/HallAir.npz']
    def digest_file(file):
        if file.suffix == '.lod':
            from acoustic_solids import read_component
            return hashlib.sha256(read_component(file.name)).hexdigest()
        with file.open('rb') as f:
            return hashlib.file_digest(f,'sha256').hexdigest()
    if extended:
        inputs.append('Work/Assembly/scene.json')
    result = {n:digest_file(piano.REC/n) for n in inputs}
    if extended:
        import csv
        # Read the current table independently of the playing caches.
        components = piano.REC/'Work/Validation/Components'
        with (piano.REC/inputs[3]).open(encoding='utf-8-sig') as f:
            designs = {row['design'] for row in csv.DictReader(f)
                       if row['materials']=='Sugar_Pine' or
                       row['part'] in ('CastIronPlate','FrontRail','SharpRail','Balance_Rail','BackRail')
                       or row['part'].startswith(('Staple_','KnuckleCore_','KnuckleFelt_','KnuckleSkin_'))
                       or row['section'].startswith(('Action/Hammers','Belly/','Case/Keybed','Case/Rim','Keys/','Dampers/'))}
        data = hashlib.sha256()
        for name in sorted(designs):
            if not name or '/' in name or '\\' in name:
                raise ValueError('Check component design')
            data.update(name.encode('utf8')+b'\0')
            data.update(bytes.fromhex(digest_file(components/(name+'.lod'))))
        result['acoustic_solids'] = data.hexdigest()
    return result


def workshop():
    """Early directional audition, retained for comparison."""
    return Setup(
        Voice(abel=True,implicit=True,pressed_density=655.,tau_scale=.58,bedding=.000012,
              treatment=.11,spread=.39,split=.49,centre=.32,striking_line=.32,
              voicing=(2.7,4.6,5.9,.64,.245,.36,.67,.95,1.65,3.1),
              mobility=.87,upper_mobility=1.72,station=.93,angle=.205,horizontal=.04,
              bass_axes=(.54,-.42,.142,.26),bass_damping=.36,bass_power=1.25,h_ratio=.048,
              tilt_loss=.52,bottom_loss=.12,longitudinal=.3,glide=1.,shear_drive=.37),
        Timber(support=10.,strength=2.55,loss=.026,diffuse=.92,localisation=.05,
               low_conductance=.68,averaging=.86,dipole=156.,guide=1.26,
               dispersion=.4,variation=.028),
        Room(early=.71,late=.68,grouped=True),Air(absorption=1.15),
        Construction(),Aperture(high=1.62,extra_load=.12),
        Array(extent=.9,gain=.89,start=820.,end=1220.,lid=.83),
        Touch(1.9,.65,1.,.46,.7),.21)


def first_trial(atlas):
    """Original release test, independent of the directional instrument."""
    base = workshop()
    v = replace(base.voice,pressed_density=0.,spread=.53,mobility=.68,upper_mobility=3.36,
                tilt_loss=.64,horizontal=-.07,angle=.235,bass_axes=(.56,-.3,.27,.31),
                bass_damping=.61,bass_power=2.,shear_drive=0.)
    wood = replace(base.timber,support=11.,loss=.024,colour=-.15,diffuse=.96,
                   low_conductance=.57,averaging=.9,dipole=158.)
    r = Room(early=.81,late=1.17,grouped=True)
    h = RecitalHall(atlas,Air(absorption=1.11))
    return Grand(wood,h),v,r,Touch(.09,.42,1.,.36,.42),.17


class Instrument:
    version = 'Recital/Resonance/8'

    def __init__(self,engine,setup,details):
        self.engine = engine
        self.setup = setup
        self.details = details

    @classmethod
    def build(cls,setup,atlas,field=None,progress=None,additional=()):
        """Prepare acoustic responses. A supplied field is reusable for
        different pianos and regulations at the same mic position."""
        if setup.wave is not None and field is None:
            raise ValueError("Specify a path to store or reload the reciprocal field")
        s = setup
        physical = ribbed.assemble(s.timber,s.build,s.voice,s.iron)
        board = Ribbed(s.timber,physical,s.radiation,s.build)
        first = cls.receive(s,atlas,field,progress,physical,board)
        if not additional:
            return first
        import arrays_room
        pairs = []
        for settings,path,other in additional:
            cfg = arrays_room.move(s,settings)
            mic = cls.receive(cfg,path,other,progress,physical,board)
            pairs.append((mic,settings['gain']))
        return arrays_room.combine(first,pairs)

    @classmethod
    def receive(cls,s,atlas,field,progress,physical,board):
        """Only the microphones move. Reuse the solved instrument."""
        hall = RecitalHall(atlas,s.air)
        panel,_ = physical
        engine = Grand(board=board,hall=hall)
        early = None
        if s.wave and s.wave.near:
            h,span,blend,start,end = s.wave.near
            if not (h<s.wave.step and s.wave.end<=start<end and span+blend<s.wave.span):
                raise ValueError('Check transition between early and main wave fields')
            early = replace(s.wave,step=h,span=span,blend=blend,start=start,end=end,near=())
        engine.pickup = Pickup(engine,physical,s.room,s.pair,near=early)
        with np.load(atlas,allow_pickle=False) as d:
            location = d['desk_m'].tolist() if 'desk_m' in d else None
            paths = dict(points=int(d['samples']),aperture=float(d['radius']),
                         misses=int(d['misses']),length=float(d['range_m']),
                         seed=int(d['seed']),arrivals=len(d['events']))
        patches = {}
        if s.wave is not None:
            import wavefield
            import wave_pickup
            if location is None:
                raise ValueError("Use a measured stage-pair position")
            if early is not None:
                import near_wave
                local = Path(field).with_suffix('.near.npz')
                if not local.exists():
                    near_wave.prepare(local,early,s.air,location,
                                      (lambda *a:progress(*a) if len(a)==2 else None)
                                      if progress is not None else None)
                impulse,_ = wave_pickup.receive(local,panel,s.air,hall.reference,
                                                 board.decay,early,location)
                report = wave_pickup.apply(engine,s.room,early,impulse,local=True)
                with np.load(local,allow_pickle=False) as f:
                    patches.update(near=asdict(early),stage_grid=json.loads(f['report'].item()),
                                   stage_replaced=report)
                del impulse
            if not Path(field).exists():
                space = wavefield.Space(s.wave,s.air)
                wavefield.observe(space,location,field,progress)
                del space
            pressure,design = wave_pickup.receive(field,panel,s.air,hall.reference,
                                                    board.decay,s.wave,location)
            report = wave_pickup.apply(engine,s.room,design,pressure)
            with np.load(field,allow_pickle=False) as f:
                patches.update(wave=asdict(design),grid=json.loads(f['report'].item()),
                               replaced=report)
        if s.recoil is not None:
            if location is None:
                raise ValueError('Recoil radiation needs the microphone coordinates')
            import crown_air
            engine.pickup.head_ir,rays = crown_air.impulse(s.voice,s.air,location,
                                                  hall.reference,porosity=s.recoil)
            patches['head_paths'] = np.count_nonzero(rays>0.,axis=(1,2)).tolist()
        return cls(engine,s,dict(seat=hall.seat,location=location,paths=paths,
                                 reference=float(hall.reference),**patches,
                                 decay=hall.decay.tolist(),masses=panel.masses.tolist(),
                                 modes=len(panel.f),lower=panel.f[:12].tolist(),
                                 residual=float(panel.mismatch),
                                 areas=engine.pickup.visible_m2.tolist(),
                                 support=getattr(panel,'report',None)))

    def play(self,notes,seconds,pedal=None,controls=None,**override):
        s = self.setup
        cfg = dict(voice=s.voice,room=s.room,touch=s.touch,sympathetic=s.sympathetic,
                   coupled=s.coupled)
        cfg.update(override)
        if cfg['voice'].length_ratio!=s.voice.length_ratio:
            raise ValueError('Rebuild the coupled plate and rear spans for new speaking lengths')
        if s.recoil is not None and cfg['touch'] is not None:
            v,w = cfg['voice'],s.voice
            if (v.pressed_density,v.wood_density,v.shank)!=(w.pressed_density,w.wood_density,w.shank):
                raise ValueError('Rebuild direct hammer radiation for a new hammer assembly')
        return self.engine.render(notes,seconds,pedal,controls,**cfg)

    def write(self,file):
        b,h,p = self.engine.board,self.engine.hall,self.engine.pickup
        _,rows,cents = wires.regulated(self.setup.voice)
        desc = dict(schema=self.version,rate=SR,setup=asdict(self.setup),
                    details=self.details,installation=digest())
        extra = {}
        if self.setup.iron is not None:
            extra = dict(casting=b.front_shape,nut=b.front_ir,plate=p.front_ir)
        if self.setup.build.rocking:
            extra.update(rocking=b.side_shape,roll=b.side_ir,lateral=p.side_ir)
        if self.setup.build.pull:
            extra.update(axial=b.pull_shape,draw=b.pull_ir,traction=p.pull_ir)
        if self.setup.recoil is not None:
            extra.update(head_ir=p.head_ir)
        with Path(file).open('xb') as f:
            np.savez(f,manifest=json.dumps(desc,ensure_ascii=False),frequencies=b.f,
                     decay=b.alpha,mass=b.mass,shape=b.shape,pressure=b.ir,
                     direct=h.direct,early=h.early,late=h.late,projection=p.ir,
                     wire_rows=np.array(rows),cents=cents,**extra)

    @classmethod
    def read(cls,file):
        with np.load(file,allow_pickle=False) as d:
            desc = json.loads(d['manifest'].item())
            if desc['schema'] not in ('Recital/Resonance/1','Recital/Resonance/2',
                                       'Recital/Resonance/3','Recital/Resonance/4','Recital/Resonance/5','Recital/Resonance/6','Recital/Resonance/7',cls.version) or desc['rate']!=SR:
                raise ValueError("Incompatible instrument")
            if desc['installation']!=digest(desc['schema'] in ('Recital/Resonance/4','Recital/Resonance/5','Recital/Resonance/6','Recital/Resonance/7',cls.version)):
                raise ValueError('Installation changed. Rebuild the acoustic preset.')
            s = Setup.read(desc['setup'])
            info = desc['details']
            _,rows,curve = wires.regulated(s.voice)
            np.testing.assert_allclose(d['wire_rows'],rows,atol=1.e-9,rtol=1.e-10)
            np.testing.assert_allclose(d['cents'],curve,atol=1.e-8,rtol=1.e-10)
            b = Ribbed.__new__(Ribbed)
            b.timber,b.aperture = s.timber,s.radiation
            b.f,b.alpha,b.mass,b.shape,b.ir = (d[k] for k in
                 ('frequencies','decay','mass','shape','pressure'))
            h = RecitalHall.__new__(RecitalHall)
            h.seat,h.decay,h.air = info['seat'],np.array(info['decay']),s.air
            h.direct,h.early,h.late = (d[k] for k in ('direct','early','late'))
            h.rays = (h.direct,h.early)
            p = Pickup.__new__(Pickup)
            p.ir,p.room = d['projection'],s.room
            if s.recoil is not None:
                p.head_ir = d['head_ir']
                if (p.head_ir.shape!=(88,2,8192) or not 0.<=s.recoil<=1.
                        or not np.isfinite(p.head_ir).all()):
                    raise ValueError('Invalid hammer radiation')
            if 'reference' in info:
                h.reference = float(info['reference'])
            p.wave = 'wave' in info
            p.local = 'near' in info
            if s.wave is not None and ('wave' not in info or s.wave!=Wave(**info['wave'])
                                       or bool(s.wave.near)!=p.local):
                raise ValueError("Mismatched acoustic field")
            p.visible_m2 = np.array(info['areas'])
            if s.iron is not None:
                b.front_shape,b.front_ir,p.front_ir = (d[k] for k in ('casting','nut','plate'))
                for x,y in [(b.front_shape,b.shape),(b.front_ir,b.ir),(p.front_ir,p.ir)]:
                    if x.shape!=y.shape or not np.isfinite(x).all():
                        raise ValueError('Invalid second port')
            if s.build.rocking:
                if s.iron is None:
                    raise ValueError('Lateral port without casting')
                b.side_shape,b.side_ir,p.side_ir = (d[k] for k in ('rocking','roll','lateral'))
                for x,y in [(b.side_shape,b.shape),(b.side_ir,b.ir),(p.side_ir,p.ir)]:
                    if x.shape!=y.shape or not np.isfinite(x).all():
                        raise ValueError('Invalid lateral port')
            if s.build.pull:
                if not s.build.membrane or not s.build.rocking:
                    raise ValueError('Axial port without eccentric beams')
                b.pull_shape,b.pull_ir,p.pull_ir = (d[k] for k in ('axial','draw','traction'))
                for x,y in [(b.pull_shape,b.shape),(b.pull_ir,b.ir),(p.pull_ir,p.ir)]:
                    if x.shape!=y.shape or not np.isfinite(x).all():
                        raise ValueError('Invalid axial port')
        if (b.ir.shape!=(88,32768) or p.ir.shape!=(88,2,32768) or
                b.shape.shape!=(88,len(b.f)) or (b.alpha<=0).any() or (b.mass<=0).any()
                or not all(np.isfinite(z).all() for z in (b.ir,p.ir,b.mass,b.f,
                    b.alpha,b.shape,h.direct,h.early,h.late))):
            raise ValueError("Invalid modal or room data")
        engine = Grand(board=b,hall=h)
        engine.pickup = p
        return cls(engine,s,info)
