#!/usr/bin/env python3
"""Use the upstream Inkscape MCP against a private, persistent Inkscape session.

Run with .inkscape-mcp-venv/bin/python. The private D-Bus session and Inkscape
profile keep these edits separate from any documents already open by the user.
No Codex settings or simulation environments are changed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get('INKSCAPE_FRAMEWORK_OUTPUT',
    str(ROOT / 'data/data/paper_framework/inkscape')))
WORK = OUT / '_working'
PROFILE = WORK / 'profile'
STATE = WORK / 'session.json'
MASTER = OUT / os.environ.get('INKSCAPE_FRAMEWORK_FILENAME', 'hero_refined.svg')


def compact(value):
    """Never send full SVGs or embedded raster data into the tool transcript."""
    if isinstance(value, str) and len(value) > 2400:
        return {'characters':len(value), 'preview':value[:500]}
    if isinstance(value, dict):
        return {k:compact(v) for k,v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


async def connect():
    PROFILE.mkdir(parents=True, exist_ok=True)
    os.environ['INKSCAPE_PROFILE_DIR'] = str(PROFILE)
    os.environ['INKSCAPE_BIN'] = '/usr/bin/inkscape'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'
    os.environ['LP_NUM_THREADS'] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['INKSCAPE_MCP_AUTO_SAVE'] = '1'
    # These imports happen after setting the profile used by extension discovery.
    from inkscape_mcp import extension_bridge, platform_support
    from inkscape_mcp.tools import live
    from inkscape_mcp.main import InkscapeMCPServer
    from loguru import logger
    logger.remove()
    logger.add(lambda s: None, level='ERROR')
    exchange = WORK / 'exchange'
    exchange.mkdir(parents=True, exist_ok=True)
    extension_bridge.EXCHANGE_DIR = exchange
    live._SCRATCH_DIR = WORK / 'scratch'
    platform_support.pycache_dir = lambda: WORK / 'pycache'
    server = InkscapeMCPServer()
    server.config.allowed_directories = [str(OUT), '/tmp']
    server.config.max_file_size_mb = 100
    if not await server.initialize():
        raise RuntimeError('Inkscape MCP failed to initialize')
    # The upstream extensions hard-code a home-directory exchange. Adapt only
    # the copies installed into this task's private profile, never global files.
    for path in extension_bridge.INSTALL_DIR.glob('*.py'):
        source = path.read_text()
        target = source.replace(
            'Path(os.path.expanduser("~/.cache/inkscape_mcp/exchange"))',
            'Path(' + repr(str(exchange)) + ')')
        if target != source:
            path.write_text(target)
    return server


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['start', 'restart-app', 'call', 'tools', 'stop'])
    parser.add_argument('tool', nargs='?')
    parser.add_argument('arguments', nargs='?', type=Path)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    server = await connect()
    if args.command in {'start', 'restart-app'}:
        if not MASTER.exists():
            raise FileNotFoundError(MASTER)
        if STATE.exists() and args.command == 'start':
            raise RuntimeError('A session record already exists; inspect before restarting')
        if args.command == 'restart-app':
            state = json.loads(STATE.read_text())
            address, bus_pid = state['bus_address'], state['bus_pid']
            if Path(f"/proc/{state['inkscape_pid']}/cmdline").exists():
                command = Path(f"/proc/{state['inkscape_pid']}/cmdline").read_bytes()
                if command:
                    raise RuntimeError('The recorded Inkscape process is still running')
        else:
            bus_output = subprocess.check_output([
                'dbus-daemon', '--session', '--fork', '--print-address=1', '--print-pid=1'],
                text=True).splitlines()
            address, bus_pid = bus_output[0], int(bus_output[1])
        os.environ['DBUS_SESSION_BUS_ADDRESS'] = address
        env = dict(os.environ)
        env['PATH'] = '/usr/bin:/bin:' + env.get('PATH', '')
        with (WORK / 'inkscape_gui.log').open('a') as log:
            app = subprocess.Popen([
                '/usr/bin/inkscape', '--with-gui', str(MASTER)],
                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        STATE.write_text(json.dumps(dict(bus_address=address, bus_pid=bus_pid,
            inkscape_pid=app.pid, document=str(MASTER), started_unix=time.time()), indent=2))
        STATE.chmod(0o600)
    elif STATE.exists():
        state = json.loads(STATE.read_text())
        os.environ['DBUS_SESSION_BUS_ADDRESS'] = state['bus_address']
    else:
        raise RuntimeError('Start the private Inkscape session first')

    from fastmcp import Client
    async with Client(server.mcp) as client:
        if args.command in {'start', 'restart-app'}:
            for _ in range(40):
                result = await client.call_tool('inkscape_live', {'operation': 'ping'})
                data = result.data
                if isinstance(data, dict) and data.get('success'):
                    print(json.dumps(compact(data), indent=2, default=str))
                    return
                await asyncio.sleep(.5)
            raise RuntimeError('The private Inkscape window did not become ready')
        if args.command == 'tools':
            tools = await client.list_tools()
            print(json.dumps([{'name': t.name, 'inputSchema': t.inputSchema} for t in tools], indent=2))
        elif args.command == 'call':
            if not args.tool or not args.arguments:
                parser.error('call requires a tool name and JSON arguments file')
            payload = json.loads(args.arguments.read_text())
            result = await client.call_tool(args.tool, payload)
            data = result.data
            print(json.dumps(compact(data), indent=2, default=str))
            if isinstance(data, dict) and data.get('success') is False:
                raise RuntimeError(data.get('error') or data.get('message'))
        elif args.command == 'stop':
            result = await client.call_tool('inkscape_live', {
                'operation': 'apply_action', 'target': 'document-save'})
            print(json.dumps(result.data, indent=2, default=str))
            await client.call_tool('inkscape_live', {
                'operation': 'apply_action', 'target': 'document-close'})
            state = json.loads(STATE.read_text())
            os.kill(state['bus_pid'], 15)
            STATE.rename(WORK / 'session_finished.json')


if __name__ == '__main__':
    asyncio.run(main())
