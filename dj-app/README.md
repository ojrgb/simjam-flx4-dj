# Sim Jam DJ

A local two-deck MIDI mixer with quantized transport, three-band isolation EQ, playlist and section analysis, and stereo WAV recording. Run it on the same host as the Viam DJ service.

```sh
uv run --python 3.12 sim-jam-dj
```

Open the [console](http://127.0.0.1:8765/) to see the decks, library and audio meters. The service creates its virtual MIDI source and selects it during reset. The app generates the Sim Jam Demo playlist on first launch. Album subdirectories in `~/Documents/Music` provide optional local playlists.

[Judge a robot handoff and run a full set](../README.md)
