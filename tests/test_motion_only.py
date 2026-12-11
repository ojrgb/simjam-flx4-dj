"""Run with PYTHONPATH=src venv/bin/python -m unittest discover -s tests."""

import asyncio
import unittest
from unittest.mock import AsyncMock, Mock

from deck import DJUnavailable
from models.simjam_test import SimJamTest
from performer import HOME, Performer


class MotionOnlyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = service = SimJamTest("test")
        service.lock = asyncio.Lock()
        service.job = service.last = None
        service.progress = {}
        service.mode = "dj_app"
        service.ready = False
        service.deck = Mock()
        service.deck.state = AsyncMock(side_effect=DJUnavailable("connection refused"))
        service.world = AsyncMock()
        service.performer = AsyncMock()
        service.performer.pose = {}

        async def turn(channel, band, action, *, verify_midi):
            await asyncio.sleep(0)
            self.assertFalse(verify_midi)
            return {"deck": channel, "band": band, "action": action}

        service.performer.turn.side_effect = turn
        self.addAsyncCleanup(service.close)

    async def command(self, kind, **args):
        return await self.service.do_command({"command": kind, **args})

    async def test_offline_reset_and_two_physical_handoffs(self):
        service = self.service
        reset = await self.command("reset")
        self.assertEqual(reset, {"reset": True, "mode": "motion_only"})
        service.performer.move.assert_any_await("right", HOME, 1.35)
        service.world.do_command.assert_awaited_with({"command": "pause"}, timeout=5)
        await self.command("run_set", transitions=2)
        await service.job
        result = await self.command("status")
        self.assertTrue(result["passed"])
        self.assertEqual(result["completed"], 2)
        turns = [call.args for call in service.performer.turn.await_args_list]
        self.assertEqual(turns[:3], [(2, b, "cut") for b in ("low", "high", "mid")])
        expected = [
            (c, b, op)
            for a, d in [(1, 2), (2, 1)]
            for b in ("low", "high", "mid")
            for c, op in [(a, "cut"), (d, "raise")]
        ]
        self.assertEqual(turns[3:], expected)
        self.assertEqual(
            [c.args for c in service.performer.press.await_args_list],
            [
                (1, "load"),
                (1, "play"),
                (2, "load"),
                (2, "play"),
                (1, "play"),
                (1, "load"),
                (1, "play"),
                (2, "play"),
            ],
        )
        self.assertTrue(
            all(
                c.kwargs["verify_button"]
                for c in service.performer.press.await_args_list
            )
        )
        service.deck.state.assert_awaited_once()
        service.deck.connect.assert_not_called()
        service.deck.feedback.assert_not_called()
        service.performer.start_feedback.assert_not_awaited()
        service.world.do_command.assert_awaited_with({"command": "pause"}, timeout=5)

    async def test_stop_then_automatic_online_reset(self):
        service = self.service
        await self.command("reset", mode="motion_only")
        service.deck.state.assert_not_awaited()
        entered = asyncio.Event()

        async def hold(*args, **kwargs):
            entered.set()
            await asyncio.Future()

        service.performer.press.side_effect = hold
        run = asyncio.create_task(self.command("run"))
        await entered.wait()
        with self.assertRaisesRegex(RuntimeError, "active"):
            await self.command("run")
        self.assertTrue((await self.command("stop"))["paused"])
        self.assertFalse((await run)["passed"])
        self.assertFalse((await self.command("status"))["running"])
        self.assertTrue((await self.command("stop"))["paused"])
        service.deck.state.side_effect = None
        service.prepare_dj_app = AsyncMock()
        self.assertEqual(await self.command("reset"), {"reset": True})
        self.assertEqual(service.mode, "dj_app")

    async def test_healthy_app_error_does_not_start_motion(self):
        self.service.deck.state.side_effect = RuntimeError("HTTP 400")
        with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
            await self.command("reset")
        self.assertFalse(self.service.ready)
        self.service.performer.turn.assert_not_awaited()
        self.service.world.do_command.assert_awaited_with(
            {"command": "pause"}, timeout=5
        )

    async def test_disconnect_between_reset_and_run(self):
        service = self.service
        service.ready = True
        service.order = ["one", "two"]
        service.performance = AsyncMock(side_effect=DJUnavailable("connection refused"))
        result = await self.command("run")
        self.assertTrue(result["passed"])
        self.assertEqual(result, await self.command("status"))
        self.assertEqual(result["mode"], "motion_only")
        self.assertTrue((await self.command("pause"))["paused"])


class ButtonStrokeTests(unittest.IsolatedAsyncioTestCase):
    async def test_spring_crosses_trigger_before_settling(self):
        sensor = AsyncMock()
        key = "sens_jnt_Btn_Play_D1"
        samples = iter([0.0, -0.00085])
        sensor.get_readings.side_effect = lambda **kwargs: {
            key: next(samples, -0.00077)
        }
        robot = Performer({}, AsyncMock(), sensor, None)
        robot.move = AsyncMock()
        await robot.press(1, "play", verify_button=True)
        self.assertEqual(sensor.get_readings.await_count, 2)

    async def test_button_that_never_crosses_threshold_fails(self):
        sensor = AsyncMock()
        sensor.get_readings.return_value = {"sens_jnt_Btn_Play_D1": -0.00077}
        robot = Performer({}, AsyncMock(), sensor, None)
        robot.move = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, "only reached -0.77 mm"):
            await robot.press(1, "play", verify_button=True)
