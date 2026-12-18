# Dec 9. Sourced by every LeWAM baseline job and script, on Bursting and in the Torch smoke test. Same paths on both.
export S=/scratch/js16012 HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp HF_HOME=/scratch/js16012/hf_home
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 SDL_VIDEODRIVER=dummy
export PATH=/scratch/js16012/bin:/opt/slurm/bin:$PATH
export H=$HJEPA_HOME
export STABLEWM_HOME=$S/baselines/lewam_port/swm_home          # LeWAM runs live in swm_home/checkpoints/<run>
P=${P:-$S/envs/hjepa/bin/python}                               # the H-JEPA interpreter: torch, h5py, hdf5plugin, hydra, timm
R=$S/H-JEPA_official; LW=$S/baselines/lewam; PORT=$S/baselines/lewam_port; K=$S/burst_lewam; L=$K/logs
CK=$STABLEWM_HOME/checkpoints
mkdir -p $TMPDIR $L 2>/dev/null
stage() { echo; echo "=== $(date '+%F %T') $*"; }

# One row per environment. Sets TRAINH5 VALH5 TRAINBYTES VALBYTES PX EVALCFG TASKDIR TASKFILE H0 RUN
#   PX = frame size of our data (64 = upsampled to 224 inside the encoder, see lewam_ours.py)
#   H0 = goal horizon at the start in frameskip-5 units given to LeWAM's planner ("" = our goal_offset_steps / 5)
#   RUN = checkpoint folder under $CK (lewam-pusht = the released Hugging Face checkpoint, revision d8e7039)
lwrow() {
  case $1 in
    pusht)    TRAINH5=pusht_expert_train;       VALH5=pusht_expert_val;        TRAINBYTES=46326087680; VALBYTES=16237932;   PX=224; EVALCFG=pusht_flat;    TASKDIR=pusht;    TASKFILE=goal_offset_75_val.pt;                  H0="";  RUN=lewam-pusht;;
    fourroom) TRAINH5=fourroom_tp35_d1;         VALH5=fourroom_tp35_d1_val;    TRAINBYTES=4060791442;  VALBYTES=162604262;  PX=224; EVALCFG=fourroom_flat; TASKDIR=fourroom; TASKFILE=fourroom_tp35_cross2_goal75_n50_d1.pt; H0="";  RUN=lw_fourroom;;
    cube)     TRAINH5=cube_single_expert_train; VALH5=cube_single_expert_val;  TRAINBYTES=72435709158; VALBYTES=1476911399; PX=224; EVALCFG=cube_flat;     TASKDIR=ogbench;  TASKFILE=goal_offset_20_pickup_val.pt;           H0="";  RUN=lw_cube;;
    reacher)  TRAINH5=reacher_train;            VALH5=reacher_val;             TRAINBYTES=62966974586; VALBYTES=1285197097; PX=224; EVALCFG=reacher_flat;  TASKDIR=reacher;  TASKFILE=goal_offset_25_val.pt;                  H0="";  RUN=lw_reacher;;
    scene)    TRAINH5=visual_scene_play_train;  VALH5=visual_scene_play_val;   TRAINBYTES=12743810248; VALBYTES=1274925584; PX=64;  EVALCFG=scene_flat;    TASKDIR=scene;    TASKFILE=goal_offset_20_val.pt;                  H0="";  RUN=lw_scene;;
    ant)      TRAINH5=visual_antmaze_medium_explore_stitch_train; VALH5=visual_antmaze_medium_stitch_val; TRAINBYTES=21977637109; VALBYTES=1385783183; PX=64; EVALCFG=ant_flat; TASKDIR=ant; TASKFILE=expert_grid_d3_n50.pt; H0=10; RUN=lw_ant;;
    *) echo "unknown environment: $1"; return 1;;
  esac
}
# METHOD = lewam (default) | gcbc. GCBC = goal-conditioned behaviour cloning built from the same codebase: ViT-tiny encoder
# (LeWM's size), MSE action-chunk head, no dynamics branch, no SIGReg, goals sampled up to 20 chunks (100 steps) ahead,
# executed reactively (no planning). Sets RUN, MPFX (result prefix), JPFX (job-name prefix), METHOD_OVR, EVAL_MODE.
method_row() {
  METHOD=${METHOD:-lewam}
  case $METHOD in
    lewam) MPFX=lewam; JPFX=lw; METHOD_OVR=""; EVAL_MODE="--mode plan"; SPE_DEFAULT=2000;;
    gcbc)  MPFX=gcbc;  JPFX=gc; RUN=gcbc_$1; METHOD_OVR="model.encoder_backbone=vit model.encoder_size=tiny model.num_states_pred=0 model.action_head=mse model.H_max=20 train.w_dyn=0 train.w_reg=0"
           EVAL_MODE="--mode policy"; SPE_DEFAULT=1000; if [ "$1" = ant ]; then H0=20; fi;;
    *) echo "unknown METHOD $METHOD"; return 1;;
  esac
}
# LeWAM training recipe: configs/train/gr.yaml unchanged, except the epoch length (SPE batches of 128 per epoch; 0 = their
# full pass over every start point) and the data plumbing (read the compressed h5 directly; 10 loader workers on 12 CPUs).
SPE_DEFAULT=2000
lw_train_args() {   # needs E, PX, TRAINH5, RUN, SPE, NW
  echo "-cp $LW/configs/train --config-name gr dataset_path=$H/$TRAINH5.h5 run_name=$RUN resume=true seed=42 \
data.source=h5 data.load_in_ram=false data.img_size=$PX data.num_workers=$NW train.steps_per_epoch=$SPE \
hydra.run.dir=$CK/$RUN/hydra ${METHOD_OVR:-} ${LW_EXTRA:-}"
}
# Renderer for MuJoCo environments: EGL on the GPU if it works, the software shims of the Reacher bundle otherwise.
gl_pick() {
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
  if $P -c "import mujoco; c=mujoco.GLContext(64,64); c.make_current(); c.free()" >/dev/null 2>&1; then echo "GL: egl"
  else unset MUJOCO_EGL_DEVICE_ID; export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=${GL_SHIMS:-$S/burst_reacher/shims}/osmesa_shim:${GL_SHIMS:-$S/burst_reacher/shims}/libgl_shim:$LD_LIBRARY_PATH; echo "GL: osmesa (software) fallback"; fi
}
# Result folder of one evaluation: $H/results/lewam_<env>/<eval config><tag>/p<seed>  (tag _hard = Reacher at 0.015 rad)
resdir() { echo ${LW_RESROOT:-$H/results}/${MPFX:-lewam}_$1/$2$3/p$4; }   # LW_RESROOT: smoke tests write elsewhere

# ---- LeWM with its own CEM planner (evaluation only, on our single-level checkpoints <env>_lewm and <env>_lewm_resid) ----
# LeWM's CEM protocol: 300 samples, 30 iterations, 30 elites (top 10%), initial std = var_scale 1 (z-scored actions),
# horizon 5 blocks of 5 actions, all 5 blocks executed before replanning, cost on the last predicted state only.
# Our CEMSolver with momentum 0 refits mean/std to the elites each round (as LeWM's); it keeps the elites in the next
# population and returns the best sample seen, and early stopping is switched off.
CEM_OVR="solver._target_=stable_worldmodel.solver.cem.CEMSolver solver.n_steps=30 solver.num_samples=300 +solver.elite_frac=0.1 +solver.momentum=0.0 +solver.early_stop_patience=0 plan_config.horizon=5 plan_config.receding_horizon=5 plan_config.cost_last_n=1"
CEM_TAG=_lewmcem
# The checkpoint of model NAME of environment E: the one trained on Bursting (same path as on Torch), else the copy in this bundle.
cem_ckpt() { local f; for f in $H/ckpts/$1/$2/seed42/$2_object.ckpt $K/ckpts_torch/$1/$2/seed42/$2_object.ckpt; do [ -f $f ] && [ -f $(dirname $f)/normalizer.pt ] && { echo $f; return 0; }; done; return 1; }
