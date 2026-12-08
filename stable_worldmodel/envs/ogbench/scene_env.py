"""OGBench Scene manipulation environment for goal-reaching evaluation.

Scene has a UR5e arm, one cube, a drawer, a window and two buttons. Button 0 locks and
unlocks the drawer, button 1 locks and unlocks the window. This module is a thin wrapper
around the SceneEnv installed with OGBench (``ogbench.manipspace.envs.scene_env``): the
model, the physics, the button logic and the success test are OGBench's own code. The
wrapper only adds what the dataset evaluator (``World.evaluate_from_dataset``) needs, in the
same way as the local CubeEnv:

- ``set_state(qpos, qvel, button_states)``: restore a recorded simulator state. The button
  states are not part of ``qpos``; OGBench keeps them in ``_cur_button_states`` and stores
  them in the dataset column ``button_states``.
- ``set_goal_state(qpos, button_states)``: use a recorded state as the goal. Success is then
  OGBench's task-mode rule (``SceneEnv._compute_successes`` and ``post_step``), all of:
  cube position within 0.04 m of the goal cube position (3-D Euclidean distance, the cube
  orientation is not tested), each button state equal to the goal button state,
  drawer slide within 0.04 m of the goal, window slide within 0.04 m of the goal.
- ``render_state`` / ``render_goal``: image of a recorded state (for example the goal).
- info dictionaries with the same keys at reset and at step, without OGBench's ``goal`` and
  ``goal_rendered`` keys (``goal`` is the goal image in this codebase).

Look of the images. The official OGBench image data (visual-scene-v0) is rendered at 64x64
from the ``front_pixels`` camera with a purple gripper and a transparent arm. OGBench ties
this look to ``ob_type='pixels'``. Here ``pixel_look=True`` (the default) gives the same
look for any ``ob_type``, so the evaluator can keep ``ob_type='states'`` as it does for Cube.

.. _OGBench:
   https://github.com/seohongpark/ogbench/
"""

import mujoco
import numpy as np
from ogbench.manipspace.envs.scene_env import SceneEnv as OGBenchSceneEnv


class SceneEnv(OGBenchSceneEnv):
    """OGBench SceneEnv with the state, goal and info interface of the dataset evaluator.

    Args:
        env_type: Unused by OGBench's SceneEnv; kept for compatibility with CubeEnv.
        ob_type: 'states' or 'pixels'. Type of the returned observation only.
        permute_blocks: Passed to OGBench (Scene has one cube, so it has no effect).
        multiview: Must be False. Scene has one pixel camera.
        height: Height of the rendered image. The dataset uses 64.
        width: Width of the rendered image. The dataset uses 64.
        pixel_look: Render with the look of OGBench's image data (``front_pixels`` camera,
            purple gripper, transparent arm) whatever ``ob_type`` is.
        visualize_info: Show the task markers. The dataset has them off.
        **kwargs: Passed to OGBench's SceneEnv (for example ``terminate_at_goal``).
    """

    def __init__(
        self,
        env_type='scene',
        ob_type='states',
        permute_blocks=False,
        multiview=False,
        height=64,
        width=64,
        pixel_look=True,
        visualize_info=False,
        **kwargs,
    ):
        if multiview:
            raise ValueError('SceneEnv has one pixel camera; multiview must be False.')
        self._multiview = False
        self._pixel_look = bool(pixel_look)
        self.env_name = 'Scene'
        self._goal_qpos = None
        self._goal_button_states = None

        super().__init__(
            env_type,
            permute_blocks=permute_blocks,
            ob_type=ob_type,
            height=height,
            width=width,
            visualize_info=visualize_info,
            **kwargs,
        )

    # Model and rendering.

    def build_mjcf_model(self):
        # OGBench recolours the gripper and makes the arm transparent only when
        # ob_type == 'pixels'. Apply the same edit for the pixel look with any ob_type.
        ob_type = self._ob_type
        if self._pixel_look:
            self._ob_type = 'pixels'
        try:
            return super().build_mjcf_model()
        finally:
            self._ob_type = ob_type

    def render(self, camera=None, *args, **kwargs):
        if camera is None and self._pixel_look:
            camera = 'front_pixels'
        return super().render(camera=camera, *args, **kwargs)

    def render_multiview(self, camera=None, *args, **kwargs):
        """Single-camera render under the name the pixel wrapper looks for (as in CubeEnv)."""
        return self.render(camera=camera, *args, **kwargs)

    # Layout of qpos.

    @property
    def qpos_layout(self):
        """Indices of the object coordinates inside qpos, read from the compiled model."""
        model = self.model
        cube = int(model.joint('object_joint_0').qposadr[0])
        return {
            'block_pos': slice(cube, cube + 3),
            'block_quat': slice(cube + 3, cube + 7),
            'buttons': [
                int(model.joint(f'buttonbox_joint_{i}').qposadr[0])
                for i in range(self._num_buttons)
            ],
            'drawer': int(model.joint('drawer_slide').qposadr[0]),
            'window': int(model.joint('window_slide').qposadr[0]),
        }

    def _as_button_states(self, button_states):
        states = np.rint(np.asarray(button_states, dtype=np.float64)).astype(np.int64)
        states = states.reshape(-1)
        if states.shape != (self._num_buttons,):
            raise ValueError(
                f'button_states must have {self._num_buttons} entries, got shape {states.shape}.'
            )
        if np.any(states < 0) or np.any(states >= self._num_button_states):
            raise ValueError(f'button_states must be 0 or 1, got {states}.')
        return states

    # State and goal.

    def set_state(self, qpos, qvel, button_states=None):
        """Restore a recorded simulator state.

        Args:
            qpos: Recorded generalized positions, shape (nq,).
            qvel: Recorded generalized velocities, shape (nv,).
            button_states: Recorded button states, shape (2,). Sets the button colours, the
                handle colours and the drawer and window locks. None keeps the current ones.
        """
        qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
        qvel = np.asarray(qvel, dtype=np.float64).reshape(-1)
        if button_states is None:
            button_states = self._cur_button_states
        super().set_state(qpos, qvel, self._as_button_states(button_states))

    def set_goal_state(self, qpos, button_states):
        """Use a recorded state as the goal of the episode.

        The goal is the object part of the state: cube position, drawer slide, window slide
        and button states. The arm pose of the goal state is not part of the success test.
        """
        qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
        if qpos.shape != (self._model.nq,):
            raise ValueError(f'goal qpos must have shape ({self._model.nq},), got {qpos.shape}.')
        button_states = self._as_button_states(button_states)
        layout = self.qpos_layout

        self._goal_qpos = qpos.copy()
        self._goal_button_states = button_states.copy()

        # Cube target: OGBench keeps it in the mocap body of the target cube.
        mocap_id = self._cube_target_mocap_ids[0]
        self._data.mocap_pos[mocap_id] = qpos[layout['block_pos']]
        self._data.mocap_quat[mocap_id] = qpos[layout['block_quat']]
        # Button, drawer and window targets, as OGBench's initialize_episode sets them.
        self._target_button_states = button_states.copy()
        self._target_drawer_pos = float(qpos[layout['drawer']])
        self._target_window_pos = float(qpos[layout['window']])
        self._model.site('drawer_handle_center_target').pos[1] = self._target_drawer_pos
        self._model.site('window_handle_center_target').pos[0] = self._target_window_pos
        mujoco.mj_forward(self._model, self._data)

    def goal_successes(self):
        """OGBench's per-object success tests for the current simulator state."""
        cube, button, drawer, window = self._compute_successes()
        return {
            'cube': bool(all(cube)),
            'button': bool(all(button)),
            'drawer': bool(drawer),
            'window': bool(window),
        }

    def render_state(self, qpos, qvel=None, button_states=None, camera=None):
        """Render a recorded state, then put the simulator back as it was."""
        saved_qpos = self._data.qpos.copy()
        saved_qvel = self._data.qvel.copy()
        saved_buttons = self._cur_button_states.copy()
        if qvel is None:
            qvel = np.zeros(self._model.nv)
        try:
            self.set_state(qpos, qvel, button_states)
            return self.render(camera=camera).copy()
        finally:
            self.set_state(saved_qpos, saved_qvel, saved_buttons)

    def render_goal(self, camera=None):
        """Render the goal state given to ``set_goal_state``."""
        if self._goal_qpos is None:
            raise ValueError('Call set_goal_state before render_goal.')
        return self.render_state(
            self._goal_qpos, button_states=self._goal_button_states, camera=camera
        )

    # Step bookkeeping and info.

    def post_step(self):
        super().post_step()
        self._success = bool(self._success)

    def _add_eval_info(self, info):
        info.pop('goal', None)
        info.pop('goal_rendered', None)
        successes = self.goal_successes()
        info['env_name'] = self.env_name
        goal_ob = getattr(self, '_cur_goal_ob', None)
        if goal_ob is not None:
            info['target'] = goal_ob
        info['success'] = bool(self._success)
        info['success_cube'] = successes['cube']
        info['success_button'] = successes['button']
        info['success_drawer'] = successes['drawer']
        info['success_window'] = successes['window']
        mocap_id = self._cube_target_mocap_ids[0]
        info['privileged/target_block_pos'] = self._data.mocap_pos[mocap_id].copy()
        info['privileged/target_button_states'] = np.asarray(
            self._target_button_states, dtype=np.int64
        ).copy()
        info['privileged/target_drawer_pos'] = np.array(
            [self._target_drawer_pos], dtype=np.float64
        )
        info['privileged/target_window_pos'] = np.array(
            [self._target_window_pos], dtype=np.float64
        )
        return info

    def get_reset_info(self):
        return self._add_eval_info(self.compute_ob_info())

    def get_step_info(self):
        return self._add_eval_info(self.compute_ob_info())
