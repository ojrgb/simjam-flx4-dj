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
            if reset != {"reset": True}:
                raise RuntimeError(reset)
            if args.set:
                cmd = {"command": "run_set", "pace": args.pace, "record": True}
                if args.transitions:
                    cmd["transitions"] = args.transitions
                print(json.dumps(await call(cmd)), flush=True)
                last = None
                while True:
                    await asyncio.sleep(2)
                    result = await call({"command": "status"}, 10)
                    if not result.get("running"):
                        break
                    if result != last:
                        print(json.dumps(result), flush=True)
                        last = result
            else:
                result = await call({"command": "run"})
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
