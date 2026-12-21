"""animagic command line."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import typer
from rich import print as rprint
from rich.table import Table

from .config import get_settings

app = typer.Typer(help="Any mesh + any animation concept -> animated asset.", no_args_is_help=True)

# the runpod SDK turns on INFO logging globally, which makes httpx print every request
import logging  # noqa: E402

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


def _settings(backend=None, provider=None, preview=None, **kw):
    return get_settings(backend=backend, video_provider=provider, preview=preview, **kw)


@app.command()
def doctor():
    """Check local tools, keys and remote backends."""
    s = _settings()
    rows = []
    rows.append(("Blender", str(s.blender_bin), Path(s.blender_bin).exists()))
    rows.append(("ffmpeg", shutil.which(s.ffmpeg_bin) or "-", bool(shutil.which(s.ffmpeg_bin))))
    rows.append(("ffprobe", shutil.which(s.ffprobe_bin) or "-", bool(shutil.which(s.ffprobe_bin))))
    rows.append(("FAL_KEY", "set" if s.fal_key else "missing", bool(s.fal_key)))
    rows.append(("RUNPOD_API_KEY", "set" if s.runpod_api_key else "missing", bool(s.runpod_api_key)))
    if s.runpod_api_key:
        try:
            from .backends.runpod_backend import RunPodBackend
            st = RunPodBackend(s).status()
            pod = st["pod"]
            if pod:
                agent = st["agent"] or {}
                ready = bool((agent.get("markers") or {}).get(".setup_done"))
                rows.append(("RunPod pod", f"{pod['id']} {pod['status']} on {pod['gpu']} (${pod['cost_per_hr']}/h)"
                             + (" setup done" if ready else " setup NOT done"), pod["status"] == "RUNNING" and ready))
            else:
                rows.append(("RunPod pod", "none (run `animagic runpod up`)", False))
        except Exception as exc:  # noqa: BLE001
            rows.append(("RunPod pod", f"error: {exc}", False))
    rows.append(("HF_TOKEN", "set" if s.hf_token else "missing (optional)", True))
    modal_ok = (Path.home() / ".modal.toml").exists()
    rows.append(("Modal auth", "~/.modal.toml" if modal_ok else "run `.venv/bin/modal setup`", modal_ok))
    if modal_ok:
        try:
            import modal
            modal.Function.from_name(s.modal_app_name, "rig").hydrate()
            rows.append((f"Modal app '{s.modal_app_name}'", "deployed", True))
        except Exception as exc:  # noqa: BLE001
            rows.append((f"Modal app '{s.modal_app_name}'", f"not deployed ({type(exc).__name__})", False))
    rows.append(("backend", s.backend, True))
    rows.append(("video provider", s.video_provider, True))
    t = Table("check", "value", "ok")
    for name, val, ok in rows:
        t.add_row(name, val, "[green]yes" if ok else "[red]no")
    rprint(t)


@app.command()
def prepare(name: str, mesh: Path,
            use_skeleton: bool = typer.Option(False, help="let SkinTokens keep the skeleton found in the mesh and re-skin it"),
            keep_rig: bool = typer.Option(False, help="mesh is already rigged and skinned: use it as-is (no GPU)"),
            force: bool = False, backend: str = typer.Option(None, help="runpod | modal | mock"),
            redo: str = typer.Option(None, help="comma list of stages to recompute: source,rig,rig_data,turnaround,rig_quality"),
            front: str = typer.Option("auto", help="facing direction: auto | +x | -x | +y | -y (Blender axes)")):
    """Rig a mesh once and render its turnaround references."""
    from .pipeline import prepare_character
    s = _settings(backend=backend)
    data = prepare_character(s, name, mesh, use_skeleton=use_skeleton, keep_rig=keep_rig, force=force,
                             redo=set(x.strip() for x in redo.split(",")) if redo else None, front=front)
    rprint(json.dumps({k: v.get("outputs") for k, v in data["stages"].items()}, indent=2, default=str))
    if data['stages']['rig_quality']['outputs']['status'] != 'passed':
        raise typer.Exit(2)


@app.command()
def check_rig(name: str, force: bool = False, profile: Path = typer.Option(None)):
    """Run local rig weight checks and independent limb pose probes; no cloud work."""
    from .pipeline import check_character_rig
    report = check_character_rig(_settings(character_profile=profile), name, force=force)
    rprint(json.dumps(report, indent=2))
    if report['status'] != 'passed':
        raise typer.Exit(2)


@app.command()
def concept(name: str, text: str, beat: list[str] = typer.Option(None, help="split the concept into ordered beats (one clip each)"),
            seed: int = 0, force: bool = False,
            from_stage: str = typer.Option(None, help="Restart a route stage; mocapanything: video|inputs|features|predict|decode|recover|opening|recover_review|skeletal|quality"),
            motion: str = typer.Option(None, help="motion source: track | rdmesh | mocapanything (experimental)"),
            mocap_config: Path = typer.Option(None, help="MoCapAnything runtime and conditioning JSON"),
            measurement_profile: Path = typer.Option(None, help="Hash-bound surface collision and source visibility checks"),
            source_video: Path = typer.Option(None, help="Existing source clip for the mocapanything route"),
            reshoot: bool = typer.Option(False, help="add a ReCamMaster orbit re-shoot as a second view for the skeleton solve"),
            prior: str = typer.Option(None, help="3D prior for the skeleton solve: none | rdmesh (R-DMesh with rectification off, +3 min GPU)"),
            contacts: float = typer.Option(None, help="foot-contact constraint weight (e.g. 20); off by default"),
            backend: str = typer.Option(None), provider: str = typer.Option(None, help="omni | h3 | h3max | mock"),
            view: str = typer.Option(None, help="camera for the clip: auto (side for locomotion) | three_quarter | side | front | back"),
            no_preview: bool = False,
            profile: Path = typer.Option(None, help="Explicit character anatomy profile; experimental constraints"),
            allow_unqualified_rig: bool = typer.Option(False, help="Explicit diagnostic override of the rig gate; failures stay recorded"),
            playback: str = typer.Option(None, help="clip intent: loop (steady cycles) | one-shot (settled ending); requires output validation"),
            clip_seconds: int = typer.Option(None), aspect: str = typer.Option(None, help="16:9 | 9:16"),
            threshold: float = typer.Option(None, help="route threshold (normalized mean vertex error)")):
    """Run one animation concept against a prepared character."""
    from .pipeline import run_concept
    s = _settings(backend=backend, provider=provider, preview=(False if no_preview else None),
                  clip_seconds=clip_seconds, aspect=aspect, route_threshold=threshold, reshoot=(True if reshoot else None),
                  motion_prior=prior, contact_weight=contacts, allow_unqualified_rig=allow_unqualified_rig, character_profile=profile,
                  mocap_config=mocap_config, measurement_profile=measurement_profile)
    summary = run_concept(s, name, text, beats=list(beat) if beat else None, seed=seed, force=force,
                          from_stage=from_stage, view=view, motion=motion, playback=playback, source_video=source_video)
    rprint(json.dumps(summary, indent=2))
    if summary.get("status") != "passed":
        raise typer.Exit(2)


@app.command()
def check_observations(rig_data: Path, tracks: Path,
                       report: Path = typer.Option(..., help="Output diagnostic JSON")):
    """Inventory saved tracking evidence per bone/subtree, without cloud calls."""
    from .stages.observations import inspect_observations
    rprint(json.dumps(inspect_observations(rig_data, tracks, report), indent=2))


@app.command()
def check_motion(concept_dir: Path, playback: str = typer.Option(None, help="loop | one-shot; defaults to saved intent"),
                 measurement_profile: Path = typer.Option(None, help="Measurement evidence; otherwise use saved profile")):
    """Gate an existing concept's actual exports locally, without regeneration."""
    from .pipeline import check_concept_motion
    if playback not in (None, "loop", "one-shot"):
        raise typer.BadParameter("playback must be loop or one-shot")
    summary = check_concept_motion(_settings(measurement_profile=measurement_profile), concept_dir, playback=playback)
    rprint(json.dumps(summary, indent=2))
    if summary["status"] != "passed":
        raise typer.Exit(2)


@app.command()
def check_playback(cache: Path, rig_data: Path,
                   mode: str = typer.Option(..., help="loop | one-shot"),
                   report: Path = typer.Option(None, help="optional JSON report path")):
    """Validate an in-place vertex bake's cycle boundary or final settled hold."""
    import numpy as np
    from . import vcache
    from .rig import load_rig
    from .stages.ik import foot_groups
    from .stages.playback import find_locomotion_loop, settled_end
    if mode not in ('loop', 'one-shot'):
        raise typer.BadParameter('mode must be loop or one-shot')
    rig = load_rig(rig_data)
    data = vcache.load(cache)
    verts = vcache.to_zup(data['verts'], data['up'])
    if verts.shape[1] != len(rig.verts_arm) or not np.array_equal(data['faces'],rig.faces):
        raise typer.BadParameter('The bake must preserve the rig mesh vertex order and faces')
    if mode == 'loop':
        result = find_locomotion_loop(verts, data['fps'], rig.diag, [g['vert_idx'] for g in foot_groups(rig)])
    else:
        result = settled_end(verts, data['fps'], rig.diag)
    result['mode'] = mode
    if report:
        report.parent.mkdir(parents=True,exist_ok=True)
        report.write_text(json.dumps(result,indent=2)+'\n')
    rprint(json.dumps(result,indent=2))
    if not result['passed']:
        raise typer.Exit(code=1)


@app.command()
def validate(name: str, action: str = "Walk", seconds: float = 4.0, with_rdmesh: bool = False, with_reshoot: bool = False,
             backend: str = typer.Option(None), view: str = typer.Option("three_quarter", help="saved turnaround camera to render from"),
             texture: str = typer.Option("none", help="none | tracking (per-part colours + noise on the render)"),
             speed: float = typer.Option(1.0, help="clip playback speed (0.5 = slow motion)"),
             zoom: float = typer.Option(1.0, help="focal-length factor (<1 = character smaller in frame, like a generated clip)"),
             reuse: bool = typer.Option(True, help="reuse an existing ground-truth render and its tracks"),
             tag: str = typer.Option(None, help="suffix for the output folder")):
    """Score tracking + IK (optionally + a re-shot second view, or R-DMesh) against an asset's own animation clip."""
    from .validate import validate as _validate
    rprint(json.dumps(_validate(_settings(backend=backend), name, action, seconds=seconds, with_rdmesh=with_rdmesh,
                                with_reshoot=with_reshoot, view=view, texture=texture, speed=speed, zoom=zoom, reuse=reuse, tag=tag), indent=2))


@app.command()
def selftest(preview: bool = False):
    """Run the whole pipeline locally with mock GPU stages and a mock video provider."""
    from .selftest import run
    res = run(_settings(), preview=preview)
    rprint(json.dumps(res, indent=2))
    raise typer.Exit(code=0 if res["ok"] else 1)


@app.command()
def turnaround(mesh: Path, out: Path, views: str = "front,three_quarter,side,back", width: int = 1280, height: int = 720):
    """Render reference views of a GLB."""
    from .blender_runner import run_script
    res = run_script(_settings(), "turnaround", input=str(mesh), out=str(out), views=views, width=width, height=height)
    rprint(json.dumps(res, indent=2))


@app.command(name="apply-bvh")
def apply_bvh(rigged: Path, bvh: Path, out: Path, preview: Path = typer.Option(None), bvh_up: str = "z"):
    """Apply a BVH to a rigged GLB and export the animated GLB."""
    from .blender_runner import run_script
    res = run_script(_settings(), "apply_bvh", input=str(rigged), bvh=str(bvh), out=str(out),
                     preview=str(preview) if preview else None, bvh_up=bvh_up)
    rprint(json.dumps(res, indent=2))


@app.command()
def status(name: str = typer.Argument(None)):
    """List prepared characters and their concepts."""
    from .workspace import Workspace
    ws = Workspace(_settings())
    for c in ws.list_characters():
        if name and c != name:
            continue
        rprint(f"[bold]{c}[/bold]")
        cdir = ws.char_dir(c) / "concepts"
        if cdir.exists():
            for p in sorted(cdir.iterdir()):
                sm = p / "summary.json"
                if sm.exists():
                    d = json.loads(sm.read_text())
                    rprint(f"  {p.name}: {d['mode']} (route mean {d['route']['mean']:.4f}) -> {d['export']}")
                else:
                    rprint(f"  {p.name}: incomplete")


runpod_app = typer.Typer(help="Manage the RunPod GPU pod that runs the rig and recon stages.", no_args_is_help=True)
app.add_typer(runpod_app, name="runpod")


def _rp():
    from .backends.runpod_backend import RunPodBackend
    return RunPodBackend(_settings())


def _log(msg: str) -> None:
    rprint(f"[dim][runpod][/dim] {msg}")


@runpod_app.command("up")
def runpod_up(no_setup: bool = typer.Option(False, help="start the pod and agent but skip the environment build")):
    """Create or resume the pod, wait for the agent, and build the environments (idempotent)."""
    rprint(json.dumps(_rp().up(log=_log, wait_setup=not no_setup), indent=2))


@runpod_app.command("status")
def runpod_status():
    """Show pod state, cost, SSH command, and agent health."""
    rprint(json.dumps(_rp().status(), indent=2))


@runpod_app.command("setup")
def runpod_setup():
    """(Re)run the environment build on the running pod."""
    b = _rp()
    b.wait_agent(_log, timeout=300)
    b.ensure_setup(_log)


@runpod_app.command("stop")
def runpod_stop():
    """Stop the pod (GPU billing stops; the /workspace volume is kept)."""
    _rp().stop()
    rprint("pod stopped")


@runpod_app.command("terminate")
def runpod_terminate(yes: bool = typer.Option(False, "--yes", help="confirm: this deletes the pod AND its volume")):
    """Delete the pod and its volume (venvs + 36 GB of weights). Irreversible."""
    if not yes:
        rprint("[red]refusing without --yes: this deletes the pod volume with the built environments and weights[/red]")
        raise typer.Exit(code=1)
    _rp().terminate()
    rprint("pod terminated")


@runpod_app.command("jobs")
def runpod_jobs():
    """List jobs known to the agent (id, status, started, command)."""
    import datetime as _dt
    for j in _rp().client(_log, ensure_setup=False).jobs():
        started = _dt.datetime.fromtimestamp(j["started"]).strftime("%H:%M:%S")
        rprint(f"{j['id']}  {j['status']:8s} {started}  rc={j.get('rc')}  {j['cmd'][:90]}")


@runpod_app.command("logs")
def runpod_logs(job: str = typer.Argument(None, help="job id (default: the setup job)"), tail: int = 20000):
    """Print a job's log tail."""
    b = _rp()
    jid = job or b.state.get("setup_job")
    if not jid:
        rprint("no job id")
        raise typer.Exit(code=1)
    print(b.job_log(jid, tail=tail))


@runpod_app.command("exec")
def runpod_exec(cmd: str, timeout: float = 120):
    """Run a shell command on the pod and print its output."""
    r = _rp().client(_log, ensure_setup=False).exec(cmd, timeout=timeout)
    print(r["stdout"], end="")
    if r["stderr"]:
        print(r["stderr"], end="", file=sys.stderr)
    raise typer.Exit(code=r["rc"])


@app.command(name="modal-deploy")
def modal_deploy():
    """Deploy the GPU stages (SkinTokens rig, R-DMesh recon) to Modal."""
    script = Path(__file__).parent / "remote" / "modal_app.py"
    sys.exit(subprocess.call([sys.executable, "-m", "modal", "deploy", str(script)]))


@app.command(name="modal-prepare-weights")
def modal_prepare_weights():
    """Download R-DMesh + Wan2.2 weights (~36 GB) into the Modal volume once."""
    script = Path(__file__).parent / "remote" / "modal_app.py"
    sys.exit(subprocess.call([sys.executable, "-m", "modal", "run", f"{script}::prepare_weights"]))


if __name__ == "__main__":
    app()


@app.command()
def review_animation(concept_dir: Path, stage: str, decision: str,
                     reviewer: str = typer.Option(...), reason: str = typer.Option(...)):
    """Record an explicitly performed review against the current evidence hashes."""
    from .workflow import record_review
    rprint(json.dumps(record_review(concept_dir, stage, decision, reviewer, reason), indent=2))


@app.command()
def benchmark_recovery(rig_data: Path, motion: Path, cameras: Path, out: Path,
                       hidden_region: str = typer.Option(...), profile: Path = typer.Option(None),
                       iterations: int = 150, max_frames: int = 48):
    """Local exact-projection observed/gap/absent controls; never calls a provider."""
    import torch
    from .recovery_benchmark import benchmark
    torch.set_num_threads(2)
    result = benchmark(_settings(ik_iters=iterations, cleanup='none', hard_track_rejections=True),
                       rig_data, motion, cameras, out, hidden_region=hidden_region, profile=profile, max_frames=max_frames)
    rprint(json.dumps(result, indent=2))


@app.command()
def replay_tracks(rig_data: Path, rigged: Path, tracks: Path, cameras: Path, out: Path,
                  source_video: Path = typer.Option(None), profile: Path = typer.Option(None),
                  diagnostic: bool = False, iterations: int = 300,
                  start: int = 0, stop: int = typer.Option(None)):
    """Re-run frozen inputs from neutral locally, with qualification and review gates."""
    import torch
    from .replay import replay
    torch.set_num_threads(2)
    report = replay(_settings(ik_iters=iterations,cleanup='none',hard_track_rejections=True),
                    rig_data,rigged,tracks,cameras,out,source_video=source_video,
                    profile=profile,diagnostic=diagnostic,start=start,stop=stop)
    rprint(json.dumps(report,indent=2))
    if report['status'] != 'passed': raise typer.Exit(2)


@app.command()
def preview_animation(asset: Path, cache: Path, cameras: Path, out: Path,
                      fixed_cameras: Path = typer.Option(None), first_frame: int = 1):
    """Render both sides of an actual export using reusable fixed cameras."""
    from .preview import preview
    rprint(json.dumps(preview(_settings(),asset,cache,cameras,out,fixed_cameras=fixed_cameras,first_frame=first_frame),indent=2))


@app.command()
def complete_cyclic(rig_data: Path, motion: Path, observations: Path, profile: Path, out: Path):
    """Fill missing periodic limb motion in a new diagnostic candidate; preserve observed bones."""
    from .completion import complete_saved
    report=complete_saved(rig_data,motion,observations,profile,out)
    rprint(json.dumps(report,indent=2))


@app.command()
def retarget_run(rig_data: Path, source: Path, mapping: Path, out: Path, fps: float = 60., cycles: int = 2):
    """Directly transfer a saved periodic 3D action using explicit anatomical correspondence."""
    from .direct_motion import retarget_run as transfer
    rprint(json.dumps(transfer(rig_data,source,mapping,out,fps=fps,cycles=cycles),indent=2))


@app.command()
def authored_motion(recipe: Path, out: Path, fit: bool = False):
    """Compile a pinned action recipe; optionally fit reviewed video points locally."""
    from .authored_motion import run_authored
    rprint(json.dumps(run_authored(recipe, out, fit=fit), indent=2))


@app.command()
def prepare_video_observations(config: Path, out: Path):
    """Propose tracked landmarks and optional jump phases locally, for review."""
    from .video_observations import prepare_observations
    rprint(json.dumps(prepare_observations(config,out),indent=2))


@app.command()
def admit_video_observations(proposals: Path, decisions: Path, out: Path):
    """Convert explicitly reviewed proposal IDs to fitter observations."""
    from .video_observations import admit_observations
    rprint(json.dumps(admit_observations(proposals,decisions,out),indent=2))


@app.command()
def reacquire_video_hands(config: Path, baseline: Path, out: Path,
                          point: list[str] = typer.Option(..., help="Explicit hand landmark identity; repeat for both hands")):
    """Test local feature-group reacquisition of gaps; preserve reviewed seed identity."""
    from .hand_reacquisition import reacquire_hands
    rprint(json.dumps(reacquire_hands(config,baseline,out,point),indent=2))
