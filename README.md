# Robot DJ at Sim Jam

Two simulated UFACTORY Lite 6 arms share a desk with an articulated DDJ-FLX4. A passing run loads two tracks, starts them in sync, swaps bass, highs and mids with a narrow two-finger gripper, and stops the outgoing deck. The score uses measured jaw contact, knob angles, MIDI received by the DJ software, deck transports, tempo and the master audio meter.

## Judge a handoff on omer

1. Open [omer in the Hackathons organization](https://app.viam.com/machine/459fc24f-c256-4f7e-8987-da2ad266e911/control?org=6d6c7293-bc67-43e4-9c8b-31c76aac27d3). On **Control**, open **simjam-test**, **scene-cam** for the desk, and **grip-cam** for a wrist-mounted side view of both fingertips. The 3D Scene also shows the arm's planning geometry.
2. On **simjam-test**, send `{"command":"reset"}`. Wait for `{"reset":true}`. The robot prepares the incoming EQ, loads the first track, and pauses physics.
3. Send `{"command":"run"}`. Allow about a minute for the arms to perform one handoff. A successful result has `passed: true`, a summary and metrics for all six EQ turns. Each cut must reach MIDI zero, and each restored band must finish near the center detent. A missed grip, silent mix, incorrect track or playhead phase error over 30 ms fails the run. The result includes beat and phrase errors at launch and after each of the six turns.
4. Send `{"command":"status"}`. After completion it returns the same result as `run`. Repeat steps 2–4 for a fresh trial. Leave viam-server and the DJ application online between trials. Physics pauses when the service finishes.

The [DJ console](http://127.0.0.1:8765/) is on the machine hosting viam-server. On the event machine, the playlist is **Shingo Nakamura - Only Silk 01** and the audio mixer uses its silent real-time output. WAV captures still contain the master audio. Set the service's `silent_audio` attribute to false to use the host's audio device.

## Run on another Apple Silicon Mac

1. Install viam-server, Git and uv. Clone this repository. Start the included DJ app on the **same computer** as viam-server and leave it running.

   ```sh
   git clone https://github.com/ojrgb/simjam-flx4-dj.git
   cd simjam-flx4-dj
   uv run --directory dj-app --python 3.12 sim-jam-dj
   ```

2. Apply [the machine configuration](machine-configs/mujoco.json) in the Viam Configure tab. It includes the simulator, two arms, cameras, a controller sensor, the DJ service and a Registry archive for the desk and deck. The Hackathons organization owns the scene archive, so the machine needs access to that package. The event machine also inherits its organization's management fragment.
3. The DJ app generates three original tracks for the **Sim Jam Demo** playlist. On a fresh machine select that playlist using `{"command":"reset","playlist":"Sim Jam Demo"}`, then follow the Control steps above. To use licensed audio you own, put the tracks in an album folder under `~/Documents/Music` before starting the DJ app and pass the resulting playlist name at reset.

### Run the exact command sequence from Python

In a second terminal at the repository root, set the machine address and supply a private machine credential JSON downloaded from Viam. The script also accepts `VIAM_API_KEY` and `VIAM_API_KEY_ID` in the environment when you omit `--credentials`.

```sh
MACHINE=omer-main.npt87cjkka.viam.cloud
CREDENTIALS="$HOME/Downloads/viam-omer-main.json"
uv run --python 3.12 --with viam-sdk==0.85.2 scripts/judge.py "$MACHINE" --credentials "$CREDENTIALS" --repeat 2
```

### Perform a set

```sh
uv run --python 3.12 --with viam-sdk==0.85.2 scripts/judge.py "$MACHINE" --credentials "$CREDENTIALS" --set --playlist "Shingo Nakamura - Only Silk 01"
```

The script resets the scene, starts `run_set`, polls `status` for the current stage, and prints the recording location on the DJ host. The default uses every individual track once, skips the continuous album mix, alternates decks and waits through the music. It chooses the next compatible Camelot key when possible and otherwise selects the next unused track in playlist order. Physics pauses while the parked arms wait for the music. Use `--pace showcase` to cue nearer each outgoing transition, or `--transitions 2` for a three-track set. The physical EQ moves take several measures. The transport arm stages above Play, then presses ahead of a phrase boundary. The mixer arm grasps the first EQ knob before the break and waits for the cue to twist. It stages the highs and mids in turn and begins each cut on the next reachable bar. The score compares both tracks’ playheads against their musical grids throughout the overlap.

## How it works

[The Python service](src/models/simjam_test.py) exposes reset, run, status and run_set. [The performer](src/performer.py) follows prerecorded joint trajectories, waits for a measured grasp, then checks the actual control position. [The MIDI bridge](src/deck.py) converts controller sensor changes to the FLX4 messages consumed by the [local mixer](dj-app). Library scrolling uses virtual encoder ticks. Load, Play and EQ changes come from physical contact in MuJoCo. The operator API selects the playlist and seeks to cue points. Use the included DJ app version so that seeking a playing master reanchors its beat grid. These calibrated trajectories are for the simulated fixture.

[Registry module](https://app.viam.com/module/hackathons/flx4-robot-dj) · [Upstream clock example](https://github.com/viam-devrel/robot-arm-clock-simjam-module) · [Apache-2.0 license](LICENSE)
