# Robot DJ at Sim Jam

Using two URs to control a DDJ FLX-4 DJ controller.

The [published Viam module](https://app.viam.com/module/hackathons/flx4-robot-dj) runs the performance. To copy the setup to another Viam machine, paste the [machine JSON](machine-configs/mujoco.json) into its Configure tab in JSON mode.

[Watch the Only Silk jog rewind preview](media/Only%20Silk%20-%20jog%20rewind%20preview.mp4).

Local DJ app with bridge included as well as physically modeled FLX-4 controller.

<img width="1726" height="915" alt="image" src="https://github.com/user-attachments/assets/4b440360-3e98-4b6f-95e5-5b8a3c7180ef" />

<img width="1191" height="716" alt="image" src="https://github.com/user-attachments/assets/8a89ec50-793e-4448-9306-2fa937a61008" />


## Judge a handoff on omer

1. Open [omer in the Hackathons organization](https://app.viam.com/machine/459fc24f-c256-4f7e-8987-da2ad266e911/control?org=6d6c7293-bc67-43e4-9c8b-31c76aac27d3). On **Control**, open **simjam-test**, **scene-cam** for the desk, and **grip-cam** for a wrist-mounted side view of both fingertips. The 3D Scene also shows the arm's planning geometry.
2. On **simjam-test**, send `{"command":"reset"}`. With the DJ app online, the robot prepares the incoming EQ, loads the first track, pauses physics and returns `{"reset":true}`. If the app is offline, the response includes `"mode":"motion_only"`. Follow the motion demo instructions below.
3. Send `{"command":"run"}`. The arms keep mixing through the playlist, alternating decks and wrapping to the first track. The first handoff returns a score after about a minute while the next song keeps playing. A successful result has `passed: true`, a summary and metrics for all six EQ turns. Each cut must reach MIDI zero, and each restored band must finish near the center detent. A missed grip, silent mix, incorrect track or playhead phase error over 30 ms fails the run. The result includes beat and phrase errors at launch and after each of the six turns.
4. Send `{"command":"status"}`. It returns the latest completed handoff. Add `"progress":true` to see the current move. Send **`{"command":"stop"}`** to end the set, stop audio and pause physics. Repeat from reset for a fresh trial.

By default, each track plays solo for at least four bars before the next deck starts on a shared phrase boundary. Loading and staging happen during the music. To change the minimum, send e.g. `{"command":"run","solo_bars":8}`. Each handoff reports the measured `solo_bars_played`. [View three consecutive handoffs on omer](test-results/bridge-up.json).

The [DJ console](http://127.0.0.1:8765/) is on the machine hosting viam-server. The [bundled DJ app](dj-app/) generates its demo tracks on first launch.

## Present without the DJ app

Use the same **simjam-test** card. Reset homes both arms, centers deck A’s EQ, cuts deck B’s EQ and pauses the scene. Send `{"command":"run"}` to loop A → B → A. The arms press Load and Play, exchange bass, highs and mids in that order, then press Play on the outgoing deck to stop it. Button travel, knob angles and finger contact come from MuJoCo. Audio and beat-sync scoring require the DJ app.

The first verified handoff returns `passed`, a summary and six measured EQ moves. The loop continues. Send `{"command":"status"}` for the latest result or add `"progress":true` for the current move. Send **`{"command":"stop"}`** to end the loop and pause physics. Reset again for a fresh start. For a silent rehearsal while the app is online, use `{"command":"reset","mode":"motion_only"}`.

On `omer`, plain `reset` and `run` completed A → B → A with the DJ server suspended. Both handoffs passed all six EQ turns. [Bridge-down test results](test-results/bridge-down.json).
