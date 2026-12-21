# OSMesa multi-chunk render bug: cause, scope and proposed fix (Dec 9 2026 audit)

Not applied. H-JEPA_official is unchanged. Test scripts and outputs: /scratch/js16012/tmp/bypass/osm_chunk_test/

## Cause
1. `mujoco.Renderer.close()` (mujoco 3.14, `mujoco/rendering/classic/renderer.py` l.334-339) frees the GL context first and the
   MjrContext after it. It does not make its own context current first.
2. With OSMesa, `mujoco/osmesa/__init__.py` `GLContext.free()` unbinds the context only if it is the current one. With EGL,
   `free()` also calls `eglReleaseThread()`, so no context is current afterwards. This is why GPU (EGL) runs are immune.
3. Under OSMesa: when an old renderer is freed while a NEWER renderer's context is current, `mjr_freeContext` deletes GL
   objects (offscreen framebuffer, textures) by id in the NEWER context. Ids are per context and start at 1, so they are
   the new renderer's objects. The new renderer then returns wrong frames.
4. `_run_chunked_eval` (`h_jepa/planning_eval.py` l.391-405) builds the next chunk's `swm.World` while `policy.env` still
   holds the previous chunk's envs. The old envs are freed at `world.set_policy(policy)` (l.393).
   - AntMaze (and HumanoidMaze, the same `ogbench/locomaze/maze.py`): the renderer is made in `__init__`
     (`initialize_renderer()`, maze.py l.215). So the new renderer exists when the old one is freed: chunk 2 onwards is corrupted.
   - Cube, Scene (`ogbench/manipspace/envs/env.py`): the renderer is made at the first `render()`, after `set_policy`. Immune,
     but only because of this order (see the 'late' rows below).
   - Reacher (dm_control `physics.render`, own context handling): immune. FourRoom (torch drawing) and Push-T (pygame/pymunk
     software surfaces): no GL, immune.

## Evidence
render_mech.py (env B rendered, env A freed, B's frame compared with a fresh renderer of the same state; 0-255 scale):
- cube  'eval' order (A freed before B's first render): max 0. 'late' order (A freed after): max 247, mean 25.
- scene 'eval': max 0. 'late': max 255, mean 87.
- ant   both orders: max 254, mean 119 / max 227, mean 69.
- reacher: max 0.
Real eval with every mujoco.Renderer frame checked against a never-freed probe renderer (osm_eval_wrap2.py):
- Cube resid seed 42, tasks 0-9 in one process: all checks max 0. Successes equal the one-process-per-task run, the GPU run and the CPU wp run.
- Scene resid o80, tasks 0-9 in one process: all checks max 0.
- AntMaze plain, 3 chunks in one process: chunk 1 max 0; chunks 2-3 max 255, mean 107-151 from render call 2 on.

## Proposed fix (minimal: one call plus a 12-line helper)
File: `/scratch/js16012/H-JEPA_official/h_jepa/planning_eval.py`, in `_run_chunked_eval`, the `finally:` at l.404-405.

```python
        finally:
            _free_mujoco_renderers(world)   # Dec 9: OSMesa frees GL objects in whatever context is current; free ours in our own context
            world.close()
```

and the helper (module level, e.g. above `_run_chunked_eval`):

```python
def _free_mujoco_renderers(world):
    """Free each MuJoCo renderer of the world's envs with its own GL context current: MjrContext first, then the context.
    mujoco.Renderer.close() does it the other way round; under OSMesa that deletes the GL objects of the NEXT chunk's renderer."""
    for e in getattr(world.envs.unwrapped, "envs", []):
        u = e.unwrapped
        for name in ("custom_renderer", "_renderer"):  # ogbench locomaze / ogbench manipspace
            r = getattr(u, name, None)
            if r is None or getattr(r, "_gl_context", None) is None:
                continue
            r._gl_context.make_current()
            if r._mjr_context is not None:
                r._mjr_context.free(); r._mjr_context = None
            r.close(); setattr(u, name, None)
```

The same `finally:` at l.526-527 (unchunked path) can take the same call; it only runs one World, so it is not exposed.
Tested by monkeypatch (osm_eval_wrap3.py, job 26160654, AntMaze plain, 3 chunks in one process, budget 30): with the fix every
frame of chunks 2 and 3 equals the probe render (max 0); without it (job 26160311, same setting) chunks 2-3 differ by max 255, mean 107-151. EGL behaviour is unchanged (freeing in the own context is also correct for EGL).

Operational alternative without a code change: one process per task (HJEPA_SHARD=t/50, as sweep_pertask.sbatch) for AntMaze
and HumanoidMaze on CPU. Cube and Scene do not need it today.

Check to keep: any CPU eval in a MuJoCo env can log a PIXCHK line per chunk (osm_eval_wrap2.py) at no planning cost.
