"""Interactive FK trajectory player for ROB1.

No hardware commands are sent. The arm is a kinematic skeleton, not a
collision model. Trajectory timestamps are relative to start_time.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider
from matplotlib.ticker import MaxNLocator


class TrajectoryPlayer:
    def __init__(
        self,
        robot,
        path,
        motion_model,
        trajectory,
        start_time=0.0,
        ring_radius=0.02,
        fps=30,
        playback_speed=0.25,
    ):
        if len(trajectory) < 2:
            raise ValueError("A trajectory needs a start and at least one target")
        if not np.isfinite(ring_radius) or ring_radius <= 0:
            raise ValueError("ring_radius must be positive [m]")
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive")
        if not np.isfinite(start_time):
            raise ValueError("Invalid start_time")

        self.timestamps = np.asarray([t for t, _ in trajectory], dtype=float)
        q = np.asarray([q for _, q in trajectory], dtype=float)
        if q.shape != (len(trajectory), 6) or not np.all(np.isfinite(q)):
            raise ValueError("Expected finite six-joint configurations")
        if (not np.all(np.isfinite(self.timestamps))
                or not np.isclose(self.timestamps[0], 0.0, atol=1e-9, rtol=0.0)
                or not np.all(np.diff(self.timestamps) > 0)):
            raise ValueError("Timestamps must start at zero and strictly increase")
        self.duration = float(self.timestamps[-1])
        self.fps = float(fps)
        self.num_commands = len(trajectory) - 1

        # Sample each coordinated movement in joint space. Insert exact
        # waypoint times as well, so single-frame stepping visits them.
        frame_count = max(2, int(np.ceil(self.duration * self.fps)) + 1)
        self.times = np.unique(np.r_[
            np.linspace(0.0, self.duration, frame_count), self.timestamps
        ])
        self.qs = np.column_stack([
            np.interp(self.times, self.timestamps, q[:, i]) for i in range(6)
        ])
        maze_local = np.asarray([
            path.get_position(float(s))
            for s in np.linspace(0.0, path.total_length, 300)
        ], dtype=float)
        theta = np.linspace(0, 2 * np.pi, 96)
        ring_local = ring_radius * np.column_stack([
            np.cos(theta), np.sin(theta), np.zeros_like(theta)
        ])

        robot_frames, maze_frames, ring_frames = [], [], []
        tcp_frames, tcp_maze_frames, maze_rotations, maze_origins = [], [], [], []
        for t, cfg in zip(self.times, self.qs):
            # CRS97.fk accepts partial q vectors and returns the partial
            # transform. These are joint origins, not solid link meshes.
            links = np.vstack([
                robot.driver.fk(cfg[:i])[:3, 3] for i in range(7)
            ])
            hoop = robot.get_hoop_pose(cfg)
            hoop_p = np.asarray(hoop.translation, dtype=float)
            hoop_r = np.asarray(hoop.rotation.rot, dtype=float)
            maze = motion_model.predict(float(start_time + t))
            maze_p = np.asarray(maze.translation, dtype=float)
            maze_r = np.asarray(maze.rotation.rot, dtype=float)

            robot_frames.append(np.vstack([links, hoop_p]))
            maze_frames.append(maze_local @ maze_r.T + maze_p)
            ring_frames.append(ring_local @ hoop_r.T + hoop_p)
            tcp_frames.append(hoop_p)
            tcp_maze_frames.append(maze_r.T @ (hoop_p - maze_p))
            maze_rotations.append(maze_r)
            maze_origins.append(maze_p)

        self.robot_frames = np.asarray(robot_frames)
        self.maze_frames = np.asarray(maze_frames)
        self.ring_frames = np.asarray(ring_frames)
        self.tcp_frames = np.asarray(tcp_frames)
        self.tcp_maze_frames = np.asarray(tcp_maze_frames)
        self.maze_rotations = np.asarray(maze_rotations)
        self.maze_origins = np.asarray(maze_origins)
        if not all(np.all(np.isfinite(a)) for a in (
                self.robot_frames, self.maze_frames, self.ring_frames,
                self.tcp_frames, self.tcp_maze_frames)):
            raise ValueError("FK or motion model returned a non-finite pose")

        self.playing = False
        self._internal_update = False
        self._last_tick = time.perf_counter()
        self.frame_index = 0
        self.fig = plt.figure(figsize=(14, 8.5), facecolor="white")
        self.fig.canvas.manager.set_window_title("ROB1 | Trajectory player")
        self.fig.subplots_adjust(left=0.04, right=0.97, top=0.90,
                                 bottom=0.245, wspace=0.04)
        self.fig.suptitle("CRS97 — trajectory player", fontsize=18,
                          fontweight="bold", y=0.96)
        self.full_ax = self.fig.add_subplot(121, projection="3d")
        self.detail_ax = self.fig.add_subplot(122, projection="3d")
        self.full_ax.set_title("Robot and maze", fontsize=12)
        self.detail_ax.set_title("Maze close-up", fontsize=12)
        self.full_ax.view_init(elev=25, azim=-55)
        self.detail_ax.view_init(elev=28, azim=-60)

        # Consistent colour coding in both views.
        self.full_lines = self._make_lines(self.full_ax, full=True)
        self.detail_lines = self._make_lines(self.detail_ax, full=False)
        self._set_bounds(self.full_ax, np.concatenate([
            self.robot_frames.reshape(-1, 3),
            self.maze_frames.reshape(-1, 3),
            self.ring_frames.reshape(-1, 3),
        ]), margin=0.035)
        self._set_bounds(self.detail_ax, np.concatenate([
            self.maze_frames.reshape(-1, 3),
            self.ring_frames.reshape(-1, 3),
        ]), margin=max(0.015, ring_radius * 0.5))
        self.full_ax.legend(loc="upper left", fontsize=9, frameon=False)
        self.detail_ax.legend(loc="upper left", fontsize=9, frameon=False)

        self.status = self.fig.text(0.5, 0.223, "", ha="center", va="center",
                                    fontsize=11, color="#16324f")
        speed_steps = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
        if not np.isfinite(playback_speed):
            raise ValueError("Invalid playback_speed")
        initial_speed = float(speed_steps[np.argmin(abs(speed_steps - playback_speed))])
        self.time_slider = Slider(
            self.fig.add_axes([0.15, 0.167, 0.70, 0.030]), "Time",
            0.0, self.duration, valinit=0.0, valfmt="%.2f s",
            color="#3776a6"
        )
        self.speed_slider = Slider(
            self.fig.add_axes([0.15, 0.114, 0.70, 0.030]), "Speed",
            0.1, 2.0, valinit=initial_speed, valstep=speed_steps,
            valfmt="%.2fx", color="#3776a6"
        )
        self.buttons = {}
        controls = [
            ("reset", "Reset", lambda _: self.seek(0.0)),
            ("back", "<< 0.5s", lambda _: self.seek(self.time_slider.val - 0.5)),
            ("prev", "< Frame", lambda _: self.step(-1)),
            ("play", "Play", self.toggle_play),
            ("next", "Frame >", lambda _: self.step(1)),
            ("forward", "0.5s >>", lambda _: self.seek(self.time_slider.val + 0.5)),
            ("end", "End", lambda _: self.seek(self.duration)),
        ]
        for i, (name, label, callback) in enumerate(controls):
            button = Button(self.fig.add_axes([0.065 + i * 0.125, 0.044, 0.115, 0.048]),
                            label, color="#e7edf3", hovercolor="#c6d9eb")
            button.on_clicked(callback)
            self.buttons[name] = button
        self.buttons["play"].color = "#d8e9f8"
        self.fig.text(0.5, 0.015,
                      "Space: play/pause   |   Left/Right: frame   |   Shift + Left/Right: jump   |   Drag: rotate",
                      ha="center", fontsize=9, color="#536475")
        self.time_slider.on_changed(self._on_seek)
        self.speed_slider.on_changed(self._on_speed)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("close_event", self._on_close)
        self.timer = self.fig.canvas.new_timer(interval=max(1, round(1000 / self.fps)))
        self.timer.add_callback(self._tick)
        self._draw(0)
        self.timer.start()
        # Keep callbacks and widgets alive for non-blocking backends as well.
        self.fig._rob1_player = self

    @staticmethod
    def _make_lines(ax, full):
        lines = {}
        if full:
            lines["robot"], = ax.plot([], [], [], "-o", color="#2e6e9e",
                                      lw=4, markersize=5, label="CRS97 links")
        lines["maze"], = ax.plot([], [], [], color="#252b32", lw=3, label="Maze")
        lines["ring"], = ax.plot([], [], [], color="#ec850c", lw=2.8, label="Hoop")
        lines["tcp"], = ax.plot([], [], [], "o", color="#ec850c", markersize=4)
        lines["trace"], = ax.plot([], [], [], "--", color="#299454", lw=1.5,
                                   label="TCP trace (world)" if full else "TCP trace (maze frame)")
        return lines

    @staticmethod
    def _set_bounds(ax, points, margin):
        low = points.min(axis=0) - margin
        high = points.max(axis=0) + margin
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.set_zlim(low[2], high[2])
        ax.set_box_aspect(high - low)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_zlabel("Z [m]")
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(labelsize=9, pad=2)
        ax.grid(True)

    @staticmethod
    def _set_line(line, points):
        line.set_data_3d(*np.asarray(points).T)

    def _draw(self, index):
        self.frame_index = int(index)
        i = self.frame_index
        self._set_line(self.full_lines["robot"], self.robot_frames[i])
        # Relative TCP history is re-expressed in the current maze frame's
        # world pose, so it remains aligned with a rotating maze.
        relative_trace = (self.tcp_maze_frames[:i+1] @ self.maze_rotations[i].T
                          + self.maze_origins[i])
        for lines, trace in ((self.full_lines, self.tcp_frames[:i+1]),
                             (self.detail_lines, relative_trace)):
            self._set_line(lines["maze"], self.maze_frames[i])
            self._set_line(lines["ring"], self.ring_frames[i])
            self._set_line(lines["tcp"], self.tcp_frames[i:i+1])
            self._set_line(lines["trace"], trace)
        t = self.times[i]
        cmd = min(self.num_commands, int(np.searchsorted(self.timestamps, t, side="right")))
        self.status.set_text(f"{t:.2f} / {self.duration:.2f} s   |   "
                             f"Move {cmd}/{self.num_commands}   |   "
                             f"Frame {i+1}/{len(self.times)}")
        self.fig.canvas.draw_idle()

    def _on_seek(self, timestamp):
        if not self._internal_update:
            self.pause()
        index = int(np.argmin(np.abs(self.times - timestamp)))
        self._draw(index)

    def _on_speed(self, _):
        self._last_tick = time.perf_counter()

    def seek(self, timestamp):
        self.pause()
        self.time_slider.set_val(float(np.clip(timestamp, 0.0, self.duration)))

    def step(self, direction):
        index = int(np.clip(self.frame_index + direction, 0, len(self.times)-1))
        self.seek(self.times[index])

    def pause(self):
        self.playing = False
        self.buttons["play"].label.set_text("Play")
        self.fig.canvas.draw_idle()

    def toggle_play(self, _event=None):
        if self.playing:
            self.pause()
            return
        if self.time_slider.val >= self.duration:
            self.seek(0.0)
        self.playing = True
        self._last_tick = time.perf_counter()
        self.buttons["play"].label.set_text("Pause")
        self.fig.canvas.draw_idle()

    def _tick(self):
        if not self.playing:
            return
        now = time.perf_counter()
        dt = now - self._last_tick
        self._last_tick = now
        t = min(self.duration, self.time_slider.val + dt * self.speed_slider.val)
        self._internal_update = True
        try:
            self.time_slider.set_val(t)
        finally:
            self._internal_update = False
        if t >= self.duration:
            self.pause()

    def _on_key(self, event):
        key = event.key
        if key in (" ", "space"):
            self.toggle_play()
        elif key == "left":
            self.step(-1)
        elif key == "right":
            self.step(1)
        elif key == "shift+left":
            self.seek(self.time_slider.val - 0.5)
        elif key == "shift+right":
            self.seek(self.time_slider.val + 0.5)
        elif key == "home":
            self.seek(0.0)
        elif key == "end":
            self.seek(self.duration)

    def _on_close(self, _):
        self.timer.stop()
        self.playing = False


def render_trajectory(
    robot,
    path,
    motion_model,
    trajectory,
    start_time=0.0,
    ring_radius=0.02,
    fps=30,
    playback_speed=0.25,
):
    """Render coordinated motions interactively using existing ROB1 objects.

    ring_radius is a visual radius in metres. The default 20 mm is illustrative;
    use the measured radius for your hardware. Timing is estimated from the
    supplied plan; this is not a dynamics or collision simulation.
    """
    player = TrajectoryPlayer(
        robot, path, motion_model, trajectory,
        start_time=start_time, ring_radius=ring_radius, fps=fps,
        playback_speed=playback_speed,
    )
    plt.show()
    return player