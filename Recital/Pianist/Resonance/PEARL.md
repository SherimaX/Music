# Recital Pearl 88

Use the [three-pedal player](PLAY_SCORE.md) for a written performance or the [continuous port](CONTACTS.md) to drive the mechanism directly. See [installation](../../../README.md) and [calibration credits](../../../CREDITS.md).

A single sounding action for all 88 keys. The recurring question is whether a high voice can float above the bottom octave while the quiet releases still give the hand somewhere to go.

## What to listen for

Begin with a melody and one deep answer. The first four-note experiment projected the moving strings without the identified D resonances. It had a dry, hollow edge. The Pearl version includes the radiating body. In the silent-key study a short C3 is repeated with the pedal up. Listen after the release. From one repetition to the next the additional key held down is none, C4, F♯4 or G4. C4 and G4 have strong common partials with C3. Only C3 receives a hammer blow. There is no gain change between trials.

The selected microphone balance lives in [Pearl-88.json](Pearl-88.json). One setting follows the entire performance. It nests the low bridge contribution underneath the calibrated resonances so the upper voice can travel across the forte. The register sensitivity, amount of local and far pressure, and room sends are recording decisions. They are separate from the physical regulation of all 88 hammer crowns.

## What is calculated

- 243 wires in 88 unisons keep their phase, transverse motion and loss through the piece. Each contact evaluates nonlinear felt compression, local wire positions and the effect of the moving string on the approaching hammer. The wool integration uses a 96 kHz step, with mechanical state exchanged every millisecond and microphone pressure at 48 kHz.
- The bridge step groups nearby frequencies. In this installation 1,867 partials share 2,620 retained structural states across 233 bands. The reduced operator exchanges mechanical work in energy coordinates. It includes up to 48 partials per key below 5 kHz. Other motion still contributes to the local string force and radiated sound. The passivity check applies to the shared linear step.
- The soundboard, casting, rocking and axial ports feed the pressure model. A short tangential contribution is calculated from complete collisions so a buffer edge cannot split a hammer impulse. Continuous key travel and the foot control each damper. Auxiliary sympathetic kernels in the older receiver are disabled here.
- Pearl's characteristic voice is an acoustic calibration on the bitKlavier D. 30 stations at 13 operating points supply the primary identified responses, with neighbouring pitches transposed and interpolated. Mechanical noises have their own responses. At every blow the code recomputes the impact relative to a stationary string at the same incoming speed. This modifies the complex excitation of the fitted resonances. The independent 88-by-13 physical trials provide a smooth sensitivity per key. Approximate decay, repeat takeover and microphone weights remain fitted parameters.
- This is a hybrid acoustic model. A single gain and opening silence follow the performance. No equalizer or compressor runs on the master. The identified radiation and the reduced bridge limit how closely this predicts a particular concert grand. For performance tests count the complete solve, radiation, room and finalization. Prepared Pearl 19 playback uses a separate algorithm.

### Long held notes

Some of the fitted radiation windows end in less than three seconds. On a low note with a raised damper this could remove the measured part of the sound while the physical strings were still vibrating. `Room.colour(..., continue_held='bounded')` follows the original modes beyond the end of a window when a damped key still has residual support. The force history, damper motion, repeated-key loss and the common soundboard come from the same solve. Stored takes use the original window by default. For the concert player keep the selection in the performance metadata and pass it back into the room on replay.

An unconstrained extension (`True`) made partials gather again late in the sound. Beyond 82% of each measured window the bounded version models declining confidence in the radiated phase with a Gaussian frequency spread of 0.70 bins. Both parameters were selected by ear. The new estimate applies to the fitted component only, before the common field and reflections. It cannot extend the physical hold. High keys without dampers retain the previous law.


## Checking the installation

The pinned installation is a numeric NPZ. The engine checks its model identity and the acoustic assembly records when it opens the instrument. `AcousticSolids.zip` contains the subset of geometry required by that check and by the acoustic computations. Leave the numeric data and the raw records unmodified.

```powershell
python -B get_instrument.py --check
python -B -X utf8 Recital/Pianist/Resonance/pearl_physics_test.py instruments/Pearl88.piano.npz output/Physics-01
```

The repository includes the run-time model via a release download. Rebuilding the installation from the original microphone sessions requires separate calibration inputs that are outside this archive.
