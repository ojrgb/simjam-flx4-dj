# Robot DJ at Sim Jam

Using two URs to control a DDJ FLX-4 DJ controller.

## Judge a handoff on omer

1. Open [omer in the Hackathons organization](https://app.viam.com/machine/459fc24f-c256-4f7e-8987-da2ad266e911/control?org=6d6c7293-bc67-43e4-9c8b-31c76aac27d3). On **Control**, open **simjam-test**, **scene-cam** for the desk, and **grip-cam** for a wrist-mounted side view of both fingertips. The 3D Scene also shows the arm's planning geometry.
2. On **simjam-test**, send `{"command":"reset"}`. Wait for `{"reset":true}`. The robot prepares the incoming EQ, loads the first track, and pauses physics.
3. Send `{"command":"run"}`. Allow about a minute for the arms to perform one handoff. A successful result has `passed: true`, a summary and metrics for all six EQ turns. Each cut must reach MIDI zero, and each restored band must finish near the center detent. A missed grip, silent mix, incorrect track or playhead phase error over 30 ms fails the run. The result includes beat and phrase errors at launch and after each of the six turns.
4. Send `{"command":"status"}`. After completion it returns the same result as `run`. Repeat steps 2–4 for a fresh trial. Leave viam-server and the DJ application online between trials. Physics pauses when the service finishes.

The [DJ console](http://127.0.0.1:8765/) is on the machine hosting viam-server. The [bundled DJ app](dj-app/) generates its demo tracks on first launch.
