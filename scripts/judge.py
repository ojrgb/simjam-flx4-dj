"""Call the same generic service that appears on the Viam Control card."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from viam.rpc.dial import DialOptions, dial
from viam.services.generic.client import GenericClient


async def main(args):
    if args.credentials:
        creds = json.loads(Path(args.credentials).expanduser().read_text())["cloud"]
        key = creds["api_key"]
        options = DialOptions.with_api_key(key["key"], key["id"])
    else:
        options = DialOptions.with_api_key(
            os.environ["VIAM_API_KEY"], os.environ["VIAM_API_KEY_ID"]
        )
    conn = await dial(args.address, options)
    try:
        service = GenericClient("simjam-test", conn.channel)

        async def call(data, timeout=180):
            return await service.do_command(data, timeout=timeout)

        for cycle in range(args.repeat):
            cmd = {"command": "reset"}
            if args.playlist:
                cmd["playlist"] = args.playlist
            reset = await call(cmd)
            print(json.dumps(reset), flush=True)
            if not reset.get("reset"):
                raise RuntimeError(reset)
            if args.set:
                cmd = {"command": "run_set", "pace": args.pace, "record": args.set}
                if args.transitions:
                    cmd["transitions"] = args.transitions
            else:
                cmd = {"command": "run"}
            try:
                result = await call(cmd)
            except asyncio.CancelledError:
                await call({"command": "stop"})
                raise
            if result.get("started"):
                print(json.dumps(result), flush=True)
                last = None
                try:
                    while True:
                        await asyncio.sleep(2)
                        result = await call({"command": "status"}, 10)
                        if not result.get("running"):
                            break
                        if result != last:
                            print(json.dumps(result), flush=True)
                            last = result
                finally:
                    if result.get("started") or result.get("running"):
                        await call({"command": "stop"})
            if result.get("mode") == "motion_only" and result.get("running"):
                # The interactive demo loops. A judge trial ends after its first score.
                await call({"command": "stop"})
                if not result.get("passed"):
                    raise RuntimeError(result["summary"])
                result = await call({"command": "status"}, 10)
            status = await call({"command": "status"}, 10)
            print(
                json.dumps(
                    {
                        "cycle": cycle + 1,
                        "result": result,
                        "status_matches": status == result,
                    }
                ),
                flush=True,
            )
            if not result.get("passed") or status != result:
                raise RuntimeError(result["summary"])
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("address")
    parser.add_argument(
        "--credentials", help="Private downloaded machine credential JSON"
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--set", action="store_true")
    parser.add_argument("--playlist")
    parser.add_argument("--transitions", type=int)
    parser.add_argument(
        "--pace", choices=["showcase", "play_through"], default="play_through"
    )
    asyncio.run(main(parser.parse_args()))
