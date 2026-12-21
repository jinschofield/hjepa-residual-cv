# Dec 8. Sourced by every lower-level job and script on Bursting. Same folder layout as on Torch.
export S=/scratch/js16012 HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp HF_HOME=/scratch/js16012/hf_home HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 UV_CACHE_DIR=/scratch/js16012/uv_cache UV_PYTHON_INSTALL_DIR=/scratch/js16012/uv_python
export PATH=/scratch/js16012/bin:/opt/slurm/bin:$PATH
export H=$HJEPA_HOME                      # exported on purpose: a child shell must see it (the Dec 6 ablation job lost it)
P=${P:-$S/envs/hjepa/bin/python}; R=$S/H-JEPA_official; K=$S/burst_lower; L=$R/logs
mkdir -p $TMPDIR $R/logs 2>/dev/null
stage() { echo; echo "=== $(date '+%F %T') $*"; }

# One row per environment. E = ant | fourroom | cube | scene | reacher.
# Sets: ENVDIR CONFIG FLATCFG TRAINH5 VALH5 TRAINBYTES VALBYTES TASKDIR TASKFILE DEF_EPOCHS
envrow() {
  case $1 in
    ant)      ENVDIR=ant;      CONFIG=ant_lewm;      FLATCFG=ant_flat;      TRAINH5=visual_antmaze_medium_explore_stitch_train; VALH5=visual_antmaze_medium_stitch_val; TRAINBYTES=21977637109; VALBYTES=1385783183; TASKDIR=ant;      TASKFILE=expert_grid_d3_n50.pt; DEF_EPOCHS=1;;
    fourroom) ENVDIR=fourroom; CONFIG=fourroom_lewm; FLATCFG=fourroom_flat; TRAINH5=fourroom_tp35_d1;         VALH5=fourroom_tp35_d1_val;         TRAINBYTES=4060791442;  VALBYTES=162604262;  TASKDIR=fourroom; TASKFILE=fourroom_tp35_cross2_goal75_n50_d1.pt; DEF_EPOCHS=4;;
    cube)     ENVDIR=cube;     CONFIG=cube_lewm;     FLATCFG=cube_flat;     TRAINH5=cube_single_expert_train; VALH5=cube_single_expert_val;       TRAINBYTES=72435709158; VALBYTES=1476911399; TASKDIR=ogbench;  TASKFILE=goal_offset_20_pickup_val.pt; DEF_EPOCHS=4;;
    scene)    ENVDIR=scene;    CONFIG=scene_lewm;    FLATCFG=scene_flat;    TRAINH5=visual_scene_play_train;  VALH5=visual_scene_play_val;        TRAINBYTES=12743810248; VALBYTES=1274925584; TASKDIR=scene;    TASKFILE=goal_offset_20_val.pt; DEF_EPOCHS=4;;
    reacher)  ENVDIR=reacher;  CONFIG=reacher_lewm;  FLATCFG=reacher_flat;  TRAINH5=reacher_train;            VALH5=reacher_val;                  TRAINBYTES=62966974586; VALBYTES=1285197097; TASKDIR=reacher;  TASKFILE=goal_offset_25_val.pt; DEF_EPOCHS=4;;
    *) echo "unknown environment: $1"; return 1;;
  esac
}
# Model name and the override that makes it residual. VAR = ord | resid.
modelname() { [ "$2" = resid ] && echo "${1}_lewm_resid" || echo "${1}_lewm"; }
extra_for() { [ "$1" = resid ] && echo "+level1.factored.mode=resid +level1.factored.lam=0" || echo ""; }
# The training arguments. One place, so the Torch smoke test and the Bursting job build the same command.
train_args() { echo "--config-name $CONFIG output_model_name=$NAME trainer.max_epochs=$EPOCHS loader.batch_size=$BATCH $EXTRA seed=42 planning_eval.enabled=false final_probing_decoding_eval.enabled=false"; }
# Renderer: EGL on the GPU if it works, the software shims of the Reacher bundle otherwise.
gl_pick() {
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
  if $P -c "import mujoco; c=mujoco.GLContext(64,64); c.make_current(); c.free()" >/dev/null 2>&1; then echo "GL: egl"
  else unset MUJOCO_EGL_DEVICE_ID; export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=$S/burst_reacher/shims/osmesa_shim:$S/burst_reacher/shims/libgl_shim:$LD_LIBRARY_PATH; echo "GL: osmesa (software) fallback"; fi
}
# Prints which nn modules of a saved model carry the residual switch (so a dropped override is seen, not assumed).
model_report() { $P - "$1" <<'PY' 2>&1 | grep -E "^MODEL" | head -6
import sys, torch
m = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
m = m.get("model", m) if isinstance(m, dict) else m
n = 0
for name, mod in (m.named_modules() if hasattr(m, "named_modules") else []):
    if hasattr(mod, "configure_factored"):
        n += 1
        print(f"MODEL {name or 'root'}: factored={bool(getattr(mod, 'factored', False))} mode={getattr(mod, 'factored_mode', 'full')} on_embed={getattr(mod, 'factored_on_embed', False)} lam={getattr(mod, 'factored_lambda', None)}")
if not n: print("MODEL no module with configure_factored found:", type(m).__name__)
PY
}
