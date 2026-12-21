# Pick the renderer: EGL on the GPU if it works, software rendering otherwise. Sourced after common.sh.
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
if $P -c "import mujoco; c=mujoco.GLContext(64,64); c.make_current(); c.free()" >/dev/null 2>&1; then echo "GL: egl"
else unset MUJOCO_EGL_DEVICE_ID; export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=$K/shims/osmesa_shim:$K/shims/libgl_shim:$LD_LIBRARY_PATH; echo "GL: osmesa (software) fallback"; fi
# Dec 4: print the environment check with the renderer chosen above (RENDER near 3 and REPLAY 0.0000 are Torch's values).
( cd $R/h_jepa; PYTHONPATH=$R:$R/h_jepa timeout 300 $P $K/jobs/reacher_envcheck.py 2>&1 | grep -E "RENDER|REPLAY|TERMINATES|Error" | cut -c1-260 | sed 's/^/ENVCHECK /' )
