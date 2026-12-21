#!/usr/bin/env python3
"""Measured Blender-service startup; no model prediction or upstream file edits.

Run the launcher with system Python. Only the service child uses the SkinTokens
venv. The opt-in lazy adapter is pinned to the inspected upstream spec.py bytes.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

SPEC_SHA256 = 'eebfd997efa912c07e2658e023614ad7e5f767a6efe9f72c06679dabe5203955'
PARSER_SHA256 = 'ac186556d424b2581d0127e579440e605909f2420ae9e48bf8f401db31114a39'


def fixed_parser(source: bytes, expected_sha: str = PARSER_SHA256) -> str:
    """Keep the armature object, not a guessed object/data-block name."""
    if hashlib.sha256(source).hexdigest() != expected_sha:
        raise RuntimeError('Unrecognized SkinTokens bpy.py; review the adapter before use')
    text = source.decode('utf-8')
    replacements = [
        ("    if len(bpy.data.armatures) > 0:\n        armature = bpy.data.armatures[0]\n        armature_name = armature.name",
         "    armature_object = get_armature()\n    if armature_object is not None:\n        armature = armature_object.data"),
        ("        armature_name = 'Armature'\n", ""),
        ("        armature = bpy.data.armatures.get('Armature')\n        armature_name = asset.armature_name if asset.armature_name is not None else 'Armature'",
         "        armature_object = bpy.context.active_object\n        armature = armature_object.data\n        if asset.armature_name is not None:\n            armature_object.name = asset.armature_name"),
        ("            armature_b = bpy.data.objects[armature_name]",
         "            armature_b = armature_object\n            bpy.context.view_layer.objects.active = armature_b"),
        ("        bpy.data.objects[armature_name].matrix_world = matrix_world",
         "        armature_object.matrix_world = matrix_world"),
        ("        armature = bpy.data.objects[armature_name]", "        armature = armature_object"),
        ("                ob.vertex_groups[name].remove(range(990))",
         "                ob.vertex_groups[name].remove(range(len(ob.data.vertices)))"),
    ]
    for old,new in replacements:
        if text.count(old) != 1:
            raise RuntimeError('SkinTokens armature construction contract changed')
        text = text.replace(old,new)
    return text


def load_adapter(name: str, path: Path, source: str):
    parent = __import__(name.rpartition('.')[0],fromlist=['_'])
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(source,str(path),'exec'),module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    setattr(parent,name.rpartition('.')[2],module)
    return module


def lazy_spec(source: bytes, expected_sha: str = SPEC_SHA256) -> str:
    if hashlib.sha256(source).hexdigest() != expected_sha:
        raise RuntimeError('Unrecognized SkinTokens spec.py; review the adapter before use')
    text = source.decode('utf-8')
    eager = 'from ..model.tokenrig import TokenRig\n'
    model_load = '    model = TokenRig.load_from_system_checkpoint(checkpoint_path=ckpt_path)'
    if text.count(eager) != 1 or text.count(model_load) != 1:
        raise RuntimeError('SkinTokens model import/load contract changed')
    # Postpone the return annotation as well as the import. Serialization,
    # TensorPacket's module identity, and get_model's behavior stay intact.
    return 'from __future__ import annotations\n'+text.replace(eager, '').replace(
        model_load, '    from ..model.tokenrig import TokenRig\n'+model_load)


def serve(root: Path, mode: str):
    started = time.monotonic()
    os.chdir(root); sys.path.insert(0, str(root))
    path = root/'src/server/spec.py'
    parser_path = root/'src/rig_package/parser/bpy.py'
    if mode == 'lazy':
        # Validate both upstream files before importing the heavy dependencies.
        source = lazy_spec(path.read_bytes())
        parser_source = fixed_parser(parser_path.read_bytes())
        load_adapter('src.server.spec',path,source)
        load_adapter('src.rig_package.parser.bpy',parser_path,parser_source)
    from src.server.bpy_server import run
    print(json.dumps({'phase':'bpy_imports', 'seconds':time.monotonic()-started,
        'mode':mode, 'model_imported':'src.model.tokenrig' in sys.modules,
        'transformers_imported':'transformers' in sys.modules,
        'spec_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'parser_sha256':hashlib.sha256(parser_path.read_bytes()).hexdigest(),
        'armature_object_fix':mode == 'lazy'}), flush=True)
    run()


def ping(url: str) -> bool:
    try:
        with urlopen(url, timeout=1) as response:
            return response.status == 200 and response.read(16) == b'pong'
    except (OSError, TimeoutError):
        return False


def ensure_service(*, root: Path, python: str, state: Path, receipt: Path,
                   timeout: float = 900, mode: str = 'lazy') -> dict:
    if timeout <= 0:
        raise ValueError('Startup timeout must be positive')
    started = time.monotonic(); state.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    url = 'http://localhost:59876/ping'; proc = None
    record = {'mode':mode, 'new_predictions':0, 'status':'starting'}
    try:
        # A retry/concurrent rig job must not launch a second cold interpreter.
        with (state/'bpy_start.lock').open('a') as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    if time.monotonic()-started >= timeout:
                        raise TimeoutError('Timed out waiting for Blender startup lock')
                    time.sleep(.25)
            if ping(url):
                record.update(status='ready', reused=True, service_mode='unverified_existing')
            else:
                log = state/f'bpy_{mode}_{time.time_ns()}.log'
                with log.open('wb') as output:
                    proc = subprocess.Popen([python, '-u', '-X', 'importtime', str(Path(__file__).resolve()),
                        '--serve', '--root', str(root), '--mode', mode], cwd=root,
                        stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                        env={**os.environ, 'XFORMERS_IGNORE_FLASH_VERSION_CHECK':'1'})
                record.update(pid=proc.pid, log=str(log), reused=False)
                while not ping(url):
                    if proc.poll() is not None:
                        raise RuntimeError(f'Blender service exited with code {proc.returncode}; see {log}')
                    if time.monotonic()-started >= timeout:
                        raise TimeoutError(f'Blender service did not become ready; see {log}')
                    time.sleep(.5)
                if proc.poll() is not None:
                    raise RuntimeError('New Blender service exited during readiness check')
                record.update(status='ready', service_mode=mode)
    except BaseException as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        # Only terminate the service started by this launcher, never an existing
        # service owned by another job. No orphaned slow imports after timeout.
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait(timeout=5)
        raise
    finally:
        record['seconds'] = time.monotonic()-started
        receipt.write_text(json.dumps(record, indent=2)+'\n')
        print(json.dumps(record), flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/workspace/SkinTokens'))
    parser.add_argument('--python', default='/workspace/venvs/skintokens/bin/python')
    parser.add_argument('--state', type=Path, default=Path('/workspace/animagic/startup'))
    parser.add_argument('--receipt', type=Path, default=Path('/workspace/animagic/startup/last.json'))
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--mode', choices=['lazy','eager'], default='lazy')
    parser.add_argument('--serve', action='store_true')
    args = parser.parse_args()
    if args.serve:
        serve(args.root.resolve(), args.mode)
    else:
        ensure_service(root=args.root.resolve(), python=args.python, state=args.state,
                       receipt=args.receipt, timeout=args.timeout, mode=args.mode)
