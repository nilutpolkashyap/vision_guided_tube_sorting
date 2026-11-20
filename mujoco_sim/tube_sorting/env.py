"""Gymnasium environment: pick a test tube from the source rack and place it in the target rack."""

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from tube_sorting import rewards
from tube_sorting.scene import load_model, tube_names

ARM_JOINTS = [f'joint_{i}' for i in range(1, 7)]
GRIPPER_JOINT = 'right_finger_bottom_joint'
GRIPPER_OPEN, GRIPPER_CLOSED = -0.1, 0.96

# Tool pointing straight down about 23 cm above the racks, fingers closing along world y.
HOME = np.array([-0.11, -0.712, 0.801, 1.571, 1.629, -1.681])

# Grasp the part of the tube that sticks out of the rack.
GRASP_HEIGHT = 0.11

# Episode length in steps for each task.
TASKS = {'pick_place': 250, 'reach': 100}

# D405 values from gen3_lite_d405.urdf.xacro.
DEPTH_NEAR, DEPTH_FAR = 0.07, 0.5


class TubeSortEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 25}

    def __init__(self, render_mode=None, use_camera=False, camera_size=(120, 160),
                 target_tube=None, task='pick_place', max_steps=None, frame_skip=20,
                 action_scale=0.05, layout_path=None):
        self.model = load_model(layout_path)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.use_camera = use_camera
        self.camera_size = camera_size
        if task not in TASKS:
            raise ValueError(f'Unknown task {task!r}, choose from {list(TASKS)}')
        self.task = task
        self.max_steps = max_steps or TASKS[task]
        self.frame_skip = frame_skip
        self.action_scale = action_scale
        self.dt = self.model.opt.timestep * frame_skip

        self.tubes = tube_names(layout_path)
        if target_tube is not None and target_tube not in self.tubes:
            raise ValueError(f'Unknown tube {target_tube!r}, choose from {self.tubes}')
        self.fixed_target = target_tube

        m = self.model
        self.arm_qpos = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self.arm_qvel = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        self.arm_range = np.array([m.jnt_range[m.joint(j).id] for j in ARM_JOINTS])
        self.gripper_qpos = m.jnt_qposadr[m.joint(GRIPPER_JOINT).id]
        self.tool_site = m.site('tool_frame').id
        self.left_finger = {m.body('left_finger_prox_link').id, m.body('left_finger_dist_link').id}
        self.right_finger = {m.body('right_finger_prox_link').id, m.body('right_finger_dist_link').id}
        self.tabletop_z = m.geom('tabletop').size[2] + m.geom('tabletop').pos[2]

        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        obs = {'state': spaces.Box(-np.inf, np.inf, shape=(37 + len(self.tubes),), dtype=np.float32)}
        if use_camera:
            h, w = camera_size
            obs['rgb'] = spaces.Box(0, 255, shape=(h, w, 3), dtype=np.uint8)
            obs['depth'] = spaces.Box(0.0, DEPTH_FAR, shape=(h, w, 1), dtype=np.float32)
        self.observation_space = spaces.Dict(obs)

        self._camera = None
        self._viewer = None
        self._frame_renderer = None
        self.target = None
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)

        q = HOME + self.np_random.uniform(-0.02, 0.02, size=6)
        self.data.qpos[self.arm_qpos] = q
        self.data.qpos[self.gripper_qpos] = GRIPPER_OPEN
        self._sync_mimic()
        self.data.ctrl[:6] = q
        self.data.ctrl[6] = GRIPPER_OPEN

        self.target = options.get('target_tube', self.fixed_target)
        if self.target is None:
            self.target = self.tubes[self.np_random.integers(len(self.tubes))]
        self.target_body = self.model.body(self.target).id
        self.goal_site = self.model.site(f'{self.target}_goal').id
        self.target_geom = self.model.geom(f'{self.target}_collision').id

        # Let the tubes settle in the rack before the episode starts.
        mujoco.mj_step(self.model, self.data, nstep=100)
        self.start_pos = self.data.xpos[self.target_body].copy()
        self.steps = 0

        if self.render_mode == 'human':
            self.render()
        return self._obs(), {'target_tube': self.target}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        target = self.data.ctrl[:6] + self.action_scale * action[:6]
        self.data.ctrl[:6] = np.clip(target, self.arm_range[:, 0], self.arm_range[:, 1])
        self.data.ctrl[6] = GRIPPER_OPEN + (action[6] + 1.0) / 2.0 * (GRIPPER_CLOSED - GRIPPER_OPEN)
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1

        s = self._task_state()
        if self.task == 'reach':
            reward, terms, success = rewards.compute_reach(s, action)
            terminated = self._tube_dropped()
        else:
            reward, terms, success = rewards.compute(s, action)
            terminated = success or self._tube_dropped()
        truncated = self.steps >= self.max_steps
        info = {'success': success, 'target_tube': self.target, 'reward_terms': terms}

        if self.render_mode == 'human':
            self.render()
        return self._obs(s), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == 'human':
            if self._viewer is None:
                from mujoco import viewer
                self._viewer = viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        elif self.render_mode == 'rgb_array':
            if self._frame_renderer is None:
                self._frame_renderer = mujoco.Renderer(self.model, 480, 640)
            self._frame_renderer.update_scene(self.data, 'overview')
            return self._frame_renderer.render()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        for renderer in (self._camera, self._frame_renderer):
            if renderer is not None:
                renderer.close()
        self._camera = self._frame_renderer = None

    def _sync_mimic(self):
        """Put the follower finger joints where the equality constraints want them."""
        g = self.data.qpos[self.gripper_qpos]
        m = self.model
        self.data.qpos[m.jnt_qposadr[m.joint('left_finger_bottom_joint').id]] = g
        for name in ['right_finger_tip_joint', 'left_finger_tip_joint']:
            self.data.qpos[m.jnt_qposadr[m.joint(name).id]] = -0.1 - 0.276 * g

    def _grasped(self):
        left = right = False
        for c in self.data.contact[:self.data.ncon]:
            if self.target_geom not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == self.target_geom else c.geom1
            body = self.model.geom_bodyid[other]
            left |= body in self.left_finger
            right |= body in self.right_finger
        return left and right

    def _tube_dropped(self):
        for name in self.tubes:
            body = self.model.body(name).id
            if self.data.xmat[body][8] < 0.5 or self.data.xpos[body][2] < self.tabletop_z - 0.01:
                return True
        return False

    def _task_state(self):
        d = self.data
        tube_pos = d.xpos[self.target_body].copy()
        tube_axis = d.xmat[self.target_body].reshape(3, 3)[:, 2].copy()
        return {
            'tool_pos': d.site_xpos[self.tool_site].copy(),
            'tube_pos': tube_pos,
            'tube_axis': tube_axis,
            'grasp_point': tube_pos + GRASP_HEIGHT * tube_axis,
            'start_pos': self.start_pos,
            'goal_pos': d.site_xpos[self.goal_site].copy(),
            'grasped': self._grasped(),
        }

    def _obs(self, s=None):
        s = s or self._task_state()
        d = self.data
        tool_quat = np.zeros(4)
        mujoco.mju_mat2Quat(tool_quat, d.site_xmat[self.tool_site])
        onehot = np.zeros(len(self.tubes))
        onehot[self.tubes.index(self.target)] = 1.0
        gripper = (d.qpos[self.gripper_qpos] - GRIPPER_OPEN) / (GRIPPER_CLOSED - GRIPPER_OPEN)
        state = np.concatenate([
            d.qpos[self.arm_qpos], d.qvel[self.arm_qvel], [gripper],
            s['tool_pos'], tool_quat,
            s['tube_pos'], d.xquat[self.target_body],
            s['grasp_point'] - s['tool_pos'],
            s['goal_pos'], s['goal_pos'] - s['tube_pos'],
            [float(s['grasped'])], onehot,
        ]).astype(np.float32)
        obs = {'state': state}
        if self.use_camera:
            obs.update(self.wrist_images())
        return obs

    def wrist_images(self):
        """RGB and metric depth from the wrist D405, clipped to its working range."""
        if self._camera is None:
            self._camera = mujoco.Renderer(self.model, *self.camera_size)
        self._camera.update_scene(self.data, 'wrist_cam')
        # Shadow maps differ by a pixel level between frames, which breaks seeded resets.
        self._camera.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        rgb = self._camera.render().copy()
        self._camera.enable_depth_rendering()
        self._camera.update_scene(self.data, 'wrist_cam')
        depth = self._camera.render().copy()
        self._camera.disable_depth_rendering()
        depth = np.where(depth < DEPTH_NEAR, 0.0, np.minimum(depth, DEPTH_FAR))
        return {'rgb': rgb, 'depth': depth[..., None].astype(np.float32)}

