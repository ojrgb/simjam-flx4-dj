"""Viam generic service for a repeatable, sensor-verified FLX4 performance."""

import asyncio
import math
import time
from typing import ClassVar

from viam.components.arm import Arm
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.components.sensor import Sensor
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import struct_to_dict

from deck import BANDS, Deck, DJUnavailable, compatible, set_order
from performer import HOME, Performer

RESOURCES = {
    "world": (GenericComponent, "sim-world"),
    "sensor": (Sensor, "control-positions"),
    "left_arm": (Arm, "left-lite6"),
    "right_arm": (Arm, "right-lite6"),
    "gripper": (Gripper, "left-gripper"),
}


class SimJamTest(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(
        ModelFamily("hackathons", "flx4-robot-dj"), "simjam-test"
    )

    @classmethod
    def new(cls, config, dependencies):
        instance = super().new(config, dependencies)
        instance.lock = asyncio.Lock()
        instance.last = None
        instance.job = None
        instance.ready = False
        instance.progress = {}
        instance.reconfigure(config, dependencies)
        return instance

    @classmethod
    def validate_config(cls, config):
        attrs = struct_to_dict(config.attributes)
        return [attrs.get(key, default) for key, (_, default) in RESOURCES.items()], []

    def reconfigure(self, config, dependencies):
        if self.lock.locked() or (self.job and not self.job.done()):
            raise RuntimeError("Cannot change the scene during a performance")
        attrs = struct_to_dict(config.attributes)
        handles = {
            k: dependencies[cls.get_resource_name(attrs.get(k, default))]
            for k, (cls, default) in RESOURCES.items()
        }
        old = getattr(self, "deck", None)
        if old:
            old.close()
        self.world = handles["world"]
        self.deck = Deck(
            attrs.get("dj_url", "http://127.0.0.1:8765"),
            attrs.get("midi_port", "Robot DJ Judge FLX4"),
        )
        self.performer = Performer(
            {"left": handles["left_arm"], "right": handles["right_arm"]},
            handles["gripper"],
            handles["sensor"],
            self.deck,
        )
        self.playlist = attrs.get("playlist", "Sim Jam Demo")
        self.mode = "dj_app"
        self.silent = bool(attrs.get("silent_audio", False))
        self.ready = False

    async def verify_deck(self, ch, field, expected):
        letter = "AB"[ch - 1]
        for _ in range(125 if expected == "playing" else 25):
            state = await self.deck.state()
            if state["decks"][letter][field] == expected:
                return state
            await asyncio.sleep(0.08)
        actual = state["decks"][letter][field]
        raise RuntimeError(
            f"Deck {letter} {field}: expected {expected}, observed {actual}"
        )

    async def load(self, ch, track):
        await self.deck.highlight(track)
        await self.performer.press(ch, "load")
        await self.verify_deck(ch, "loaded_track_id", track["id"])

    async def prepare_scene(self, motion_only):
        await self.world.do_command({"command": "reset"}, timeout=5)
        await self.world.do_command({"command": "play"}, timeout=5)
        await asyncio.sleep(0.25)
        self.performer.pose.clear()
        if not motion_only:
            await self.performer.start_feedback()
        for band, _, _ in BANDS:
            await self.performer.turn(2, band, "cut", verify_midi=not motion_only)
        await self.performer.move("left", HOME, 1.35)

    async def prepare_dj_app(self, initial, playlist):
        if initial["audio"]["recording"]["active"] or initial.get("capture", {}).get(
            "active"
        ):
            raise RuntimeError("Finish the active DJ recording before resetting")
        chosen = playlist or self.playlist
        pl = next(
            (
                p
                for p in initial["library"]["playlists"]
                if chosen in (p["name"], p["id"])
            ),
            None,
        )
        if not pl:
            raise ValueError(f"Playlist not available: {chosen}")
        await self.deck.connect()
        await self.deck.request("/audio/disable", {})
        await self.deck.request(
            "/reset",
            {"judged_mode": False, "quantize_mode": "phrase", "preset": "test"},
        )
        await self.deck.request("/playlists/" + pl["id"] + "/select", {})
        self.order = set_order((await self.deck.state())["library"]["tracks"])
        self.playlist_name = pl["name"]
        await self.prepare_scene(False)
        await self.load(1, self.order[0])
        state = await self.deck.state()
        assert (
            state["decks"]["A"]["transport"] == "paused"
            and state["sync"]["sync_enabled"]
        )
        for band, _, _ in BANDS:
            assert (
                abs(state["measured_midi"]["deck_a"]["eq_" + band]["raw"] - 8192) < 400
            )
            assert state["measured_midi"]["deck_b"]["eq_" + band]["raw"] <= 75

    async def reset(self, playlist=None, *, motion_only=False):
        self.ready = False
        self.last = None
        self.progress = {"stage": "reset"}
        try:
            if not motion_only:
                try:
                    initial = await self.deck.state(timeout=2)
                    self.mode = "dj_app"
                    await self.prepare_dj_app(initial, playlist)
                except DJUnavailable:
                    motion_only = True
            if motion_only:
                self.mode = "motion_only"
                self.progress["mode"] = self.mode
                await self.performer.stop_feedback()
                self.deck.close()
                await self.prepare_scene(True)
                await self.performer.press(1, "load", verify_button=True)
                await self.performer.move("right", HOME, 1.35)
        finally:
            try:
                await self.performer.stop_feedback()
            finally:
                self.progress = {}
                await self.world.do_command({"command": "pause"}, timeout=5)
        self.ready = True
        if motion_only:
            self.last = {"mode": self.mode, "stage": "ready", "running": False}
            return {"reset": True, "mode": self.mode}
        return {"reset": True}

    async def wait_while_parked(self, ch, position):
        head = (await self.deck.state())["decks"]["AB"[ch - 1]]["playhead_sec"]
        if position - head <= 5:
            return await self.wait_for_head(ch, position)
        await self.performer.stop_feedback()
        await self.world.do_command({"command": "pause"}, timeout=5)
        try:
            await self.wait_for_head(ch, position)
        finally:
            await self.world.do_command({"command": "play"}, timeout=5)
            await self.performer.start_feedback()

    async def wait_for_head(self, ch, position):
        letter = "AB"[ch - 1]
        deadline = time.monotonic() + max(12, position + 10)
        while time.monotonic() < deadline:
            state = await self.deck.state()
            self.peak = max(self.peak, state["meters"]["master"]["peak_linear"])
            deck = state["decks"][letter]
            if deck["transport"] != "playing":
                raise RuntimeError(f"Deck {letter} stopped before its transition")
            remaining = position - deck["playhead_sec"]
            if remaining <= 0:
                return
            await asyncio.sleep(min(1.0, max(0.02, remaining * 0.6)))
        raise TimeoutError("Audio playhead did not reach the transition")

    async def handoff(self, index, pace):
        src, dst = self.order[index : index + 2]
        a, b = (1, 2) if index % 2 == 0 else (2, 1)
        la, lb = "AB"[a - 1], "AB"[b - 1]
        self.progress.update(
            stage="load",
            outgoing=src["title"],
            incoming=dst["title"],
            transition=index + 1,
        )
        await self.load(b, dst)
        state = await self.deck.state()
        if state["decks"][la]["transport"] != "playing":
            raise RuntimeError("Outgoing deck stopped while loading the incoming track")
        head = state["decks"][la]["playhead_sec"]
        beat = 60 / src["bpm"]
        bar = beat * src["beats_per_bar"]
        last_safe = src["duration_sec"] - 50
        sections = [
            s
            for s in src.get("sections", [])
            if s["type"] in ("break", "outro")
            and head + 10 < s["start_sec"] < last_safe
        ]
        sections.sort(
            key=lambda s: (
                pace == "play_through" and s["start_sec"] < 0.5 * src["duration_sec"],
                s["start_sec"],
            )
        )
        target = (
            max(head + 12, min(src["duration_sec"] * 0.63, last_safe))
            if pace == "play_through"
            else head + 12
        )
        boundary = (
            sections[0]["start_sec"]
            if sections
            else src["first_downbeat_sec"]
            + bar * int((target - src["first_downbeat_sec"]) / bar + 1)
        )
        phrase = bar * src["phrase_bars"]
        first = src["first_downbeat_sec"]
        boundary = (
            first
            + max(
                round((boundary - first) / phrase),
                math.ceil((head + 2 * phrase + 3 - first) / phrase),
            )
            * phrase
        )
        preroll = 2 * phrase + 4.0
        seek = max(0, boundary - preroll)
        if pace == "showcase" and seek > head:
            await self.deck.request("/decks/" + la + "/seek", {"position_sec": seek})
        body = next((s for s in dst.get("sections", []) if s["type"] == "body"), None)
        incoming_phrase = 60 / dst["bpm"] * dst["beats_per_bar"] * dst["phrase_bars"]
        start = dst["first_downbeat_sec"]
        body_start = body["start_sec"] if body else dst["entry_cue_sec"]
        cue = (
            start
            + max(0, round((body_start - start) / incoming_phrase) - 1)
            * incoming_phrase
        )
        await self.deck.request("/decks/" + lb + "/seek", {"position_sec": cue})
        self.progress["stage"] = "cue"
        self.peak = 0.0
        await self.wait_while_parked(a, max(0, boundary - preroll))
        # Stage the Play finger before the previous phrase boundary. The DJ
        # engine quantizes the physical button edge to that boundary.
        await self.performer.press(
            b,
            "play",
            before_stroke=lambda: self.wait_for_head(a, boundary - phrase - 0.85),
        )
        state = await self.verify_deck(b, "transport", "playing")
        if (
            state["decks"][lb]["loaded_track_id"] != dst["id"]
            or not state["sync"]["sync_enabled"]
        ):
            raise RuntimeError("Incoming track or sync state changed during launch")
        if (
            abs(
                state["decks"][la]["effective_bpm"]
                - state["decks"][lb]["effective_bpm"]
            )
            > 0.1
        ):
            raise RuntimeError("Deck tempos did not lock")
        sync_samples = []

        def score_alignment(state):
            outgoing, incoming = state["decks"][la], state["decks"][lb]
            if outgoing["transport"] != "playing" or incoming["transport"] != "playing":
                raise RuntimeError("A deck stopped before the EQ exchange finished")
            if not state["sync"]["sync_enabled"]:
                raise RuntimeError("Beat sync switched off")
            length = src["beats_per_bar"] * src["phrase_bars"]
            diff = outgoing["beat_total"] - incoming["beat_total"]
            ms = 60000 / outgoing["effective_bpm"]
            beat_err = abs((diff + 0.5) % 1 - 0.5) * ms
            phrase_err = abs((diff + length / 2) % length - length / 2) * ms
            sync_samples.append((beat_err, phrase_err))
            if phrase_err > 30:
                raise RuntimeError(
                    f"Audio playhead alignment missed by {phrase_err:.1f} ms"
                )

        score_alignment(state)
        timing = {}

        async def start_twist(band):
            current = await self.deck.state()
            head = current["decks"][la]["playhead_sec"]
            # Use the next reachable bar after the preceding pair of EQ turns.
            target = (
                boundary
                if band == "low"
                else first + math.ceil((head - first + 0.05) / bar) * bar
            )
            await self.wait_for_head(a, target)
            now = await self.deck.state()
            timing[band] = {
                "target_playhead_sec": target,
                "grasp_ready_before_cue_s": round(target - head, 3),
                "wrist_command_after_cue_ms": round(
                    1000 * (now["decks"][la]["playhead_sec"] - target), 1
                ),
            }

        moves = []
        for band, _, _ in BANDS:
            self.progress["stage"] = "EQ " + band
            moves.append(
                await self.performer.turn(
                    a, band, "cut", before_twist=lambda: start_twist(band)
                )
            )
            score_alignment(await self.deck.state())
            moves.append(await self.performer.turn(b, band, "raise"))
            score_alignment(await self.deck.state())
        await self.performer.move("left", HOME, 1.3)
        await self.performer.press(a, "play")
        state = await self.verify_deck(a, "transport", "paused")
        if state["decks"][lb]["transport"] != "playing":
            raise RuntimeError("Incoming deck stopped during handoff")
        self.peak = max(self.peak, state["meters"]["master"]["peak_linear"])
        if self.peak <= 1e-5:
            raise RuntimeError("Both decks ran but the master bus was silent")
        return {
            "staging": timing,
            "sync_observations": len(sync_samples),
            "max_beat_error_ms": round(max(e[0] for e in sync_samples), 2),
            "max_phrase_error_ms": round(max(e[1] for e in sync_samples), 2),
            "sampled_master_peak": self.peak,
            "boundary_sec": boundary,
            "from": src["title"],
            "to": dst["title"],
            "from_id": src["id"],
            "to_id": dst["id"],
            "incoming_deck": lb,
            "compatible_key": compatible(src, dst),
            "bpm": state["decks"][lb]["effective_bpm"],
            "start_metrics": state["decks"][lb]["last_start_metrics"],
            "moves": moves,
        }

    async def performance(self, count, pace, record):
        started = time.monotonic()
        result = {
            "passed": False,
            "summary": "Performance did not complete",
            "metrics": {"handoffs": []},
        }
        metrics = result["metrics"]
        recording = False
        self.ready = False
        try:
            self.progress = {"stage": "start", "total": count, "completed": 0}
            await self.world.do_command({"command": "play"}, timeout=5)
            await self.performer.start_feedback()
            await self.deck.request("/audio/enable", {"offline_realtime": self.silent})
            if record:
                await self.deck.request("/recording/start", {})
                recording = True
            await self.performer.press(1, "play")
            await self.verify_deck(1, "transport", "playing")
            for i in range(count):
                metrics["handoffs"].append(await self.handoff(i, pace))
                self.progress["completed"] = i + 1
            last = 2 if count % 2 else 1
            if pace == "play_through":
                await self.wait_while_parked(
                    last, max(0, self.order[count]["duration_sec"] - 7)
                )
            else:
                await asyncio.sleep(1)
            await self.performer.press(last, "play")
            await self.verify_deck(last, "transport", "paused")
            result.update(
                passed=True,
                summary=f"Completed {count} verified handoff(s) across {count + 1} tracks",
            )
        except DJUnavailable:
            raise
        except Exception as exc:
            result["summary"] = (
                f"{self.progress.get('stage', 'start')}: {type(exc).__name__}: {exc}"
            )
        finally:
            cleanup = []
            if recording:
                try:
                    audio = await self.deck.request("/recording/stop", {})
                    metrics["recording"] = {
                        k: audio.get(k)
                        for k in ("path", "duration_sec", "dropped_blocks")
                    }
                    if audio.get("dropped_blocks", 0) > 0:
                        cleanup.append("audio recorder dropped blocks")
                except Exception as exc:
                    cleanup.append(str(exc))
            for fn in (
                lambda: self.deck.request("/audio/disable", {}),
                self.performer.stop_feedback,
                lambda: self.world.do_command({"command": "pause"}, timeout=5),
            ):
                try:
                    await fn()
                except Exception as exc:
                    cleanup.append(str(exc))
            if cleanup:
                result["passed"] = False
                result["summary"] += "; cleanup: " + "; ".join(cleanup)
            metrics.update(
                run_time_s=round(time.monotonic() - started, 2),
                playlist=self.playlist_name,
                pace=pace,
            )
            self.last = result
            self.progress = {}
        return result

    async def motion_loop(self, limit, first):
        completed = 0
        last_moves = []
        failure = None
        try:
            await self.world.do_command({"command": "play"}, timeout=5)
            await self.performer.press(1, "play", verify_button=True)
            while limit is None or completed < limit:
                a, b = (1, 2) if completed % 2 == 0 else (2, 1)
                self.progress.update(
                    stage="load", outgoing="AB"[a - 1], incoming="AB"[b - 1]
                )
                await self.performer.press(b, "load", verify_button=True)
                self.progress["stage"] = "play"
                await self.performer.press(b, "play", verify_button=True)
                moves = []
                for band, _, _ in BANDS:
                    self.progress["stage"] = "EQ " + band
                    moves.append(
                        await self.performer.turn(a, band, "cut", verify_midi=False)
                    )
                    moves.append(
                        await self.performer.turn(b, band, "raise", verify_midi=False)
                    )
                self.progress["stage"] = "stop outgoing deck"
                await self.performer.move("left", HOME, 1.3)
                await self.performer.press(a, "play", verify_button=True)
                completed += 1
                last_moves = moves
                self.progress.update(completed=completed)
                self.last = {
                    "mode": "motion_only",
                    "running": True,
                    "completed": completed,
                    "passed": True,
                    "summary": f"Verified physical handoff {completed}: {'AB'[a - 1]} to {'AB'[b - 1]}",
                    "metrics": {"last_moves": moves},
                }
                if not first.done():
                    first.set_result(self.last)
        except Exception as exc:
            failure = f"{self.progress.get('stage')}: {exc}"
        finally:
            try:
                await self.world.do_command({"command": "pause"}, timeout=5)
            except Exception as exc:
                failure = f"{failure or 'Pause failed'}: {exc}"
            self.progress = {}
            finished = limit is not None and completed == limit
            self.last = {
                "mode": "motion_only",
                "running": False,
                "completed": completed,
                "stage": "failed"
                if failure
                else ("complete" if finished else "stopped"),
                "summary": failure or f"Completed {completed} physical handoff(s)",
                "metrics": {"last_moves": last_moves},
            }
            self.last["passed"] = not failure and (finished or completed > 0)
        return self.last

    def start_motion(self, limit=None):
        self.ready = False
        self.progress = {"mode": "motion_only", "stage": "start", "completed": 0}
        first = asyncio.get_running_loop().create_future()
        self.job = asyncio.create_task(self.motion_loop(limit, first))

        def finished(task):
            # Stop can arrive before the worker's first instruction.
            if not first.done():
                result = (
                    self.last
                    if self.last and "passed" in self.last
                    else {
                        "mode": "motion_only",
                        "running": False,
                        "passed": False,
                        "summary": "Stopped before the first physical handoff",
                        "metrics": {},
                    }
                )
                first.set_result(result)

        self.job.add_done_callback(finished)
        return first

    async def run_task(self, count, pace, record, loop_if_offline):
        try:
            return await self.performance(count, pace, record)
        except DJUnavailable:
            try:
                await self.reset(motion_only=True)
            except Exception as exc:
                self.last = {
                    "mode": "motion_only",
                    "passed": False,
                    "summary": f"Could not prepare motion-only demo: {exc}",
                    "metrics": {},
                }
                return self.last
            first = self.start_motion(None if loop_if_offline else count)
            if loop_if_offline:
                return await first
            return {"started": True, **self.progress}

    async def cancel_job(self):
        if self.job and not self.job.done():
            self.job.cancel()
            await asyncio.gather(self.job, return_exceptions=True)
        self.job = None

    async def do_command(self, command, **kwargs):
        kind = command.get("command")
        if kind == "status":
            if self.progress:
                if self.progress.get("mode") == "motion_only" and self.progress.get(
                    "completed"
                ):
                    if not command.get("progress"):
                        return self.last
                    return {**self.last, **self.progress}
                return {"running": True, **self.progress}
            return self.last or {"passed": None, "summary": "No run yet", "metrics": {}}
        if kind not in ("reset", "run", "run_set", "stop", "pause"):
            raise ValueError("Use reset, run, run_set, status or stop")
        mode = command.get("mode", "auto")
        if kind == "reset" and mode not in ("auto", "motion_only"):
            raise ValueError("reset mode must be auto or motion_only")
        async with self.lock:
            active = self.job and not self.job.done()
            if kind in ("stop", "pause"):
                await self.cancel_job()
                await self.world.do_command({"command": "pause"}, timeout=5)
                self.ready = False
                self.progress = {}
                if not self.last or self.last.get("stage") == "ready":
                    self.last = {
                        "stage": "stopped",
                        "mode": self.mode,
                        "running": False,
                    }
                return {"stopped": True, "paused": True, **self.last}
            if active:
                if kind != "reset" or self.mode != "motion_only":
                    raise RuntimeError("A performance is already active")
                await self.cancel_job()
            if kind == "reset":
                self.job = asyncio.create_task(
                    self.reset(
                        command.get("playlist"), motion_only=mode == "motion_only"
                    )
                )
                job = self.job
            else:
                if not self.ready:
                    raise ValueError("Send reset before starting a performance")
                if self.mode == "motion_only":
                    limit = None
                    if kind == "run_set":
                        limit = command.get("transitions", 2)
                        if (
                            type(limit) not in (int, float)
                            or not float(limit).is_integer()
                            or limit < 1
                        ):
                            raise ValueError("transitions must be a positive integer")
                        limit = int(limit)
                    first = self.start_motion(limit)
                    if kind == "run_set":
                        return {"started": True, **self.progress}
                    job = first
                else:
                    job = self.start_app_run(kind, command)
                    if kind == "run_set":
                        return {"started": True, "transitions": self.progress["total"]}
        return await job

    def start_app_run(self, kind, command):
        count = 1 if kind == "run" else command.get("transitions", len(self.order) - 1)
        if (
            type(count) not in (int, float)
            or not float(count).is_integer()
            or not 1 <= count < len(self.order)
        ):
            raise ValueError(
                "transitions must fit the selected playlist without repeats"
            )
        pace = command.get("pace", "showcase" if kind == "run" else "play_through")
        if pace not in ("showcase", "play_through"):
            raise ValueError("pace must be showcase or play_through")
        self.ready = False
        self.progress = {
            "stage": "starting",
            "total": int(count),
            "completed": 0,
        }
        self.job = asyncio.create_task(
            self.run_task(
                int(count),
                pace,
                kind == "run_set" and bool(command.get("record", True)),
                kind == "run",
            )
        )
        return self.job

    async def close(self):
        await self.cancel_job()
        await self.performer.stop_feedback()
        self.deck.close()
