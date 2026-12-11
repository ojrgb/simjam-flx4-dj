import asyncio
import unittest
from unittest.mock import AsyncMock, Mock

from models.simjam_test import SimJamTest


class LiveSetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.s = s = SimJamTest("live-set")
        s.mode, s.ready, s.silent = "dj_app", True, False
        s.lock, s.job, s.last, s.progress = asyncio.Lock(), None, None, {}
        s.playlist_name = "test"
        s.order = [
            {
                "id": str(i),
                "title": str(i),
                "bpm": 120,
                "beats_per_bar": 4,
                "phrase_bars": 4,
                "first_downbeat_sec": 0,
                "entry_cue_sec": 0,
            }
            for i in range(3)
        ]
        s.world, s.deck, s.performer = AsyncMock(), AsyncMock(), AsyncMock()
        s.deck.close = Mock()
        self.addAsyncCleanup(s.close)

    async def test_run_returns_first_score_and_wraps_playlist_with_alternating_decks(
        self,
    ):
        s = self.s
        loaded = {"A": "0", "B": None}
        decks = {"A": "paused", "B": "empty"}
        launches = []
        clock = 0.0
        launch = 0.0
        wrapped = asyncio.Event()

        async def load(ch, track):
            nonlocal clock
            if len(launches) == 4:
                wrapped.set()
                await asyncio.Future()
            loaded["AB"[ch - 1]] = track["id"]
            clock += 3

        async def state():
            return {
                "clock": {"audio_time_sec": clock},
                "sync": {
                    "master_bpm": 120,
                    "grid_active": True,
                    "sync_enabled": True,
                    "grid_origin_audio_time_sec": 0,
                },
                "meters": {"master": {"peak_linear": 0.2}},
                "decks": {
                    letter: {
                        "loaded_track_id": loaded[letter],
                        "transport": decks[letter],
                        "last_start_metrics": {"actual_start_audio_time_sec": launch},
                        "effective_bpm": 120,
                        "beat_total": clock * 2,
                        "playhead_sec": clock,
                    }
                    for letter in "AB"
                },
            }

        async def wait(ch, target, **kwargs):
            nonlocal clock
            self.assertTrue(kwargs["audio_clock"])
            clock = max(clock, target)
            await asyncio.sleep(0)

        async def press(ch, kind, before_stroke=None):
            nonlocal clock, launch
            letter = "AB"[ch - 1]
            if before_stroke:
                await before_stroke()
                launch = (int(clock // 8) + 1) * 8
                clock = launch
                launches.append((letter, loaded[letter]))
            decks[letter] = "paused" if decks[letter] == "playing" else "playing"

        async def turn(ch, band, action, *, before_twist=None):
            nonlocal clock
            if before_twist:
                await before_twist()
            clock += 1
            return {"band": band, "action": action}

        s.load = load
        s.wait_while_parked = s.wait_for_head = wait
        s.deck.state.side_effect = state
        s.performer.press.side_effect = press
        s.performer.turn.side_effect = turn
        first = await asyncio.wait_for(
            s.do_command({"command": "run", "solo_bars": 6}), 3
        )
        self.assertTrue(first["running"] and first["passed"])
        self.assertEqual(first["completed"], 1)
        await asyncio.wait_for(wrapped.wait(), 3)
        self.assertEqual(launches, [("B", "1"), ("A", "2"), ("B", "0"), ("A", "1")])
        result = await s.do_command({"command": "status"})
        self.assertEqual(result["completed"], 4)
        self.assertEqual(len(result["metrics"]["handoffs"]), 1)
        self.assertGreaterEqual(result["metrics"]["handoffs"][0]["solo_bars_played"], 6)
        self.assertEqual(
            [
                c.args[0]
                for c in s.deck.request.await_args_list
                if c.args[0].endswith("/seek")
            ],
            ["/decks/B/seek", "/decks/A/seek", "/decks/B/seek", "/decks/A/seek"],
        )
        stopped = await s.do_command({"command": "stop"})
        self.assertTrue(stopped["paused"] and stopped["passed"])
        self.assertFalse(stopped["running"])
        s.deck.pause_transports.assert_awaited_once()
        s.world.do_command.assert_awaited_with({"command": "pause"}, timeout=5)

    async def test_invalid_solo_bars_leaves_reset_ready(self):
        for bad in [False, 0, -1, 1.5, "4"]:
            with self.assertRaisesRegex(ValueError, "solo_bars"):
                await self.s.do_command({"command": "run", "solo_bars": bad})
            self.assertTrue(self.s.ready)
