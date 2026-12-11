"""Play one trajectory at a time and verify that the controller actually moved."""

import asyncio
import json
import math
from datetime import timedelta
from pathlib import Path

from viam.components.arm import Arm

from deck import BANDS, BUTTON_THRESHOLDS

HOME = [0, 0, 90, 0, 90, 0]
POSES = json.loads(Path(__file__).with_name("poses.json").read_text())


class Performer:
    def __init__(self, arms, gripper, sensor, deck):
        self.arms, self.gripper, self.sensor, self.deck = arms, gripper, sensor, deck
        self.pose = {}
        self.bridge = None

    async def start_feedback(self):
        if self.bridge is not None:
            await self.stop_feedback()
        self.deck.previous.clear()
        self.deck.down.clear()
        await self.sample()
        self.bridge = asyncio.create_task(self._listen())

    async def sample(self):
        readings = await self.sensor.get_readings(timeout=4)
        self.deck.feedback(readings)
        return readings

    async def _listen(self):
        while True:
            await self.sample()
            await asyncio.sleep(0.013)

    async def stop_feedback(self):
        if self.bridge is not None:
            task, self.bridge = self.bridge, None
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def move(self, side, target, seconds):
        if self.bridge is not None and self.bridge.done():
            self.bridge.result()
        arm = self.arms[side]
        if side not in self.pose:
            self.pose[side] = list((await arm.get_joint_positions(timeout=3)).values)
        start = self.pose[side]
        distance = max(abs(a - b) for a, b in zip(start, target))
        if distance < 0.001:
            return
        seconds = max(seconds, 1.875 * distance / 167, math.sqrt(5.78 * distance / 950))
        n = math.ceil(seconds * 70)
        points = []
        for i in range(n + 1):
            x = i / n
            f = x**3 * (10 - 15 * x + 6 * x * x)
            points.append(
                Arm.TrajectoryPoint(
                    time=timedelta(seconds=seconds * x),
                    positions=[a + (b - a) * f for a, b in zip(start, target)],
                )
            )

        async def batches():
            yield points

        async for _ in arm.move_through_joint_positions_streamed(
            batches(), timeout=seconds + 9
        ):
            pass
        self.pose[side] = list(target)

    async def press(self, channel, kind, before_stroke=None, *, verify_button=False):
        side = "left" if channel == 1 else "right"
        pose = POSES[f"{channel}_{kind}"]
        if side == "left":
            await self.gripper.open(timeout=3)
        await self.move(side, pose["high"], 1.4)
        await self.move(side, pose["hover"], 0.5)
        if before_stroke:
            await before_stroke()

        async def stroke():
            await self.move(side, pose["press"], 0.32)
            await asyncio.sleep(0.09)
            await self.move(side, pose["hover"], 0.32)

        if verify_button:
            key = f"sens_jnt_Btn_{kind.title()}_D{channel}"
            threshold = BUTTON_THRESHOLDS[kind]
            for _ in range(2):
                deepest = 0.0
                moving = asyncio.create_task(stroke())
                try:
                    while not moving.done():
                        readings = await self.sensor.get_readings(timeout=3)
                        deepest = min(deepest, readings[key])
                        if deepest < threshold:
                            break
                        await asyncio.sleep(0.013)
                    await moving
                finally:
                    if not moving.done():
                        moving.cancel()
                        await asyncio.gather(moving, return_exceptions=True)
                if deepest < threshold:
                    break
            else:
                raise RuntimeError(
                    f"Deck {channel} {kind} only reached {deepest * 1000:.2f} mm"
                )
        else:
            await stroke()
        await self.move(side, pose["high"], 0.52)
        await self.move(side, HOME, 1.25)

    async def turn(
        self, ch, band, mode, retry=True, before_twist=None, *, verify_midi=True
    ):
        pose = POSES[f"{ch}_{band}_{mode}"]
        stem = next(s for name, s, _ in BANDS if name == band)
        sensor_key = f"sens_jnt_Knob_EQ_{stem}_CH{ch}"
        start_deg = math.degrees(
            (await self.sensor.get_readings(timeout=3))[sensor_key]
        )
        # Travel is relative to the observed knob angle. The soft stop absorbs the
        # small extra cut angle; the MIDI bridge still demands an actual end stop.
        degrees = max(6, 135 - start_deg + 7) if mode == "cut" else start_deg
        fraction = degrees / (137 if mode == "cut" else 135)
        turn_end = [a + fraction * (b - a) for a, b in zip(pose["grip"], pose["end"])]
        clear = [c + b - a for c, b, a in zip(pose["clear"], turn_end, pose["end"])]
        await self.gripper.open(timeout=3)
        await self.move("left", pose["hover"], 1.25)
        await self.move("left", pose["grip"], 0.55)
        await self.gripper.grab(timeout=3)
        try:
            await asyncio.sleep(0.28)
            consecutive = 0
            for _ in range(24):
                grasp = await self.gripper.is_holding_something(timeout=3)
                consecutive = consecutive + 1 if grasp.is_holding_something else 0
                if consecutive >= 3:
                    break
                await asyncio.sleep(0.05)
            else:
                raise RuntimeError(
                    f"Opposing fingers did not grasp channel {ch} {band}"
                )
            if before_twist:
                await before_twist()
            task = asyncio.create_task(
                self.move("left", turn_end, max(0.45, 2.15 * abs(fraction)))
            )
            checks = []
            try:
                while not task.done():
                    hold = await self.gripper.is_holding_something(timeout=3)
                    checks.append(bool(hold.is_holding_something))
                    await asyncio.sleep(0.023)
                await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            if len(checks) < 3 or sum(checks) / len(checks) < 0.65:
                raise RuntimeError(
                    f"Lost grasp on channel {ch} {band}: {sum(checks)}/{len(checks)} samples"
                )
            await asyncio.sleep(0.12)
        finally:
            await self.gripper.open(timeout=3)
        await asyncio.sleep(0.2)
        await self.move("left", clear, 0.48)
        measured = await self.sensor.get_readings(timeout=4)
        angle = math.degrees(measured[sensor_key])
        reached = angle >= 134.5 if mode == "cut" else abs(angle) <= 6
        midi = {}
        if verify_midi:
            self.deck.feedback(measured)
            state = await self.deck.state()
            name = "deck_a" if ch == 1 else "deck_b"
            raw = state["measured_midi"][name]["eq_" + band]["raw"]
            midi["midi"] = raw
            reached = reached and (
                raw == 0 if mode == "cut" else abs(raw - 8192) <= 400
            )
        if not reached:
            if retry:
                return await self.turn(
                    ch, band, mode, retry=False, verify_midi=verify_midi
                )
            raise RuntimeError(
                f"Channel {ch} {band} {mode}: {angle:.2f} degrees, MIDI {midi.get('midi', 'offline')}"
            )
        return {
            "deck": ch,
            "band": band,
            "action": mode,
            "angle_deg": round(angle, 2),
            **midi,
            "firm_samples": sum(checks),
            "samples": len(checks),
        }
