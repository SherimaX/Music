# Playing Pearl with physical contacts

[Instrument](PEARL.md) · [fixed Press](KEY_PRESS.md) · [runnable study](contact_example.py) · [mechanics](physical_contacts.py) · [recording](pearl_studio.py)

Launch from the project root in a fresh Python process after installing [the model and dependencies](../../../README.md). The example uses the salon position and produces a short stereo WAV, contact data and force feedback in a new directory.

```powershell
$r = 'Recital/Pianist/Resonance'
$piece = 'output/Pearl-controller-01'
python -B -u "$r/contact_example.py" "$piece/Trial"
```

For a sensor or a hand, supply the path of each pressure centre. No target pitch onset, note end, hammer speed or velocity is needed. The numbers 21 through 108 identify physical keys.

```python
from Recital.Pianist.Resonance.pearl_studio import Studio
from Recital.Pianist.Resonance.physical_contacts import Point, Contact, solve, WireImpulse

studio = Studio("output/controller/Work")
touch = Contact(60, (
    Point.polar(.25, (-4, 21), 2., direction_deg=0., angle_deg=20.),
    Point(.29, (0, 33), (.3, -.4, -1.8), finger_axis=(0, 1, -2)),
    Point(.56, (2, 46), (0, 0, -.9)),
    Point(.59, (2, 46), (0, 0, 0)),
), "right index")
p = solve(3.2, [touch], damper=[(.36,0),(.45,.9),(1.4,.9),(1.5,0)])
print(p.blows, p.feedback[60]["rotation_deg"].max())
take = p.take(studio)
take.meta["footprint"] = True
stereo, timing = studio.render(take)
```

The result is unmastered 48 kHz stereo float32. Check peaks before playback. Use a single gain for the take as in the example. Replay a saved physical take with `studio.render(studio.piano.C.engine.Take.read(path, studio.grand))`. Pass a Path. The ordinary concert CLI has different room settings and rejects this new route. Existing score playback, fixed Press and archived settings remain on their original path. Studio also accepts `studio.score(doc)` for salon score dictionaries. Set the footprint flag in metadata for durable replay. A render keyword overrides it for one audition.

## What reaches the strings

- Seconds from zero, strictly increasing within each contact. A track is active from the first knot up to, excluding, the last. Interpolate position and world force components linearly. The last value can be nonzero for an instantaneous release. Overlap or exchange contacts freely. Use separate tracks across keys. Source names and finger axes are descriptive only.
- Position is in mm on the rotating key, x right from its centre, y into the piano from the common white front. Check `key_press.surface(key)` for flat regions. World force is in N, x right, y inward, z up. Polar tilt is 0–90° from down, azimuth 0° inward and 90° right. The pressure centre and finger axis can change independently. The local normal is unilateral. Each contact has a 0.54 friction limit before torques add. The guide takes the two off-axis moments. There is no skin, slip trajectory, side-wall collision, key twist or automatic detection of the touched key.
- At 4 kHz plus every knot, integrate the existing key-dependent mass, resistance and drag with a midpoint force. Default action travel is 9.15 mm. Rotation comes from the shared hand geometry. At 8.35 mm solve the crossing within the step. A 4.93 ratio launches the hammer over 1.95 mm under gravity. A missed flight has `at=None`. Below escape there is no blow at all. After escape the effective 65 g key mass, hard stops, re-engagement at 6.10 mm or less, 12 ms collision allowance and inelastic pickup are estimates. The jack and backcheck are reduced to these rules. Releasing the key cannot recall a launched hammer.
- For incremental feedback use `a = Action(60)`, then `a.advance(end_seconds, [point.on(60)])` with the midpoint samples of **all** current contacts and steps up to 0.25 ms. Use an empty list during release. Read `a.state()` for travel, speed, rotation, flight and individual loads. Batch `solve` keeps 1 ms travel and summed load feedback, limiter flags, arming, work and escape, predicted arrival, release, reset and rest times. A repeat can precede rest. A brief excursion entirely inside 1 ms can be absent from the sampled trace. Audio is offline. The player receives no real-time haptic signal.
- Each pedal independently takes (second, fraction) knots in [0,1], starting and ending at zero. Right pedal drives the tray. Soft shifts the crown at impact. On an upward crossing of 0.5, sostenuto captures damped keys with at least 73% travel, including silent keys. It supports 5 percentage points below captured depth until release with a 12 ms return. The rule uses actual lever travel even with the common tray raised. It estimates tab selection. No two-foot constraints are assumed.
- The native solver sends the real 1 kHz support lanes through the head and landing models, bypassing the legacy 85% strike guard. Hammer run-up is capped at the computed flight. Arrival and unrounded m/s enter the 96 kHz felt and moving-wire collision. The 243 wires, 88 courses and reciprocal millisecond plate exchange persist across blows. The optional Studio inspection callback receives actual impulses, head heights, grip and individual wire loads, arrival diagnostics, dry field, action and physical microphones. See [audio tests](contact_audio_test.py).
- A downstream logarithmic calibration coordinate from speed still drives the existing fitted radiation, level and action noise. No angular brightness control is applied. The fitted release noise uses first upward motion and a fixed 0.55 return parameter. Silent presses have no separate key-bed noise. Near the bottom of the fitted speed range level is extrapolated. Over-range blows above coordinate 127 are rejected. Leave room for all returns and the acoustic tail. Maximum duration is below 40 minutes and the receiver accepts up to 65,000 hits. Memory is duration dependent.

## Direct wire input

Pass `impulses=[WireImpulse(580,60,0,.27,.00032,.00008)]` to solve. This is a transverse impulse at 580 ms on zero-based wire 0 of C4, 27% along the speaking length, in vertical and lateral N·s. The experimental limit is 2 mN·s resultant. [wire_port.py](wire_port.py) projects it onto ideal pinned-string shapes with the installed effective modal mass. The solver splits at the integer millisecond, adds complex modal velocity, wakes the course and continues through the same damper, plate and microphone paths. No surrogate hammer or fitted hammer radiation is added. The physical field alone can be much quieter. Check the chosen wire exists.

The schedule and apply functions are the extension point for additional mechanical sources. A continuous bow, pluck constraint, hand directly damping a wire, prepared objects, cabinet impacts and general collision geometry remain unsupported. Impulse shape, engagement thresholds and damper calibration have not been validated against a particular acoustic piano.

## Reproducing the studies

The native path accepts pressure and position as functions of time. The fixed Press input takes one contact per notated strike. Use [FastPearl](FastPearl/README.md) for the shared audio pipeline and the timing study.

```powershell
$r = 'Recital/Pianist/Resonance'
$job = 'output/contact-check-01'
python -B -X utf8 "$r/physical_contacts_test.py"
python -B -u -X utf8 "$r/contact_audio_test.py" "$job/Checks" "$job/Work"
python -B -u -X utf8 "$r/release_study.py" "examples/two-chords.json" "$job/Listen" "$job/Work"
```

The audio regression exercises a silent key, string impulses with a lifted or seated damper, the same push expressed as angles or a vector, different release times, three pedal lanes and a repeated key. The release study renders short matched-level comparisons. These tests establish what the implementation does. Direct measurements from a particular acoustic piano would be needed to establish accuracy for that instrument.
