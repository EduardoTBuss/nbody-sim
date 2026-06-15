"""Space-grade 2D Pygame visualization of the N-body Solar System.

This module is a *pure renderer/driver*: it never reimplements gravity or
time-stepping. All physics comes from the existing engine:

  * accelerations  <- src.forces.accelerations
  * one time step  <- src.integrators.get_integrator(name).step(...)
  * diagnostics    <- src.diagnostics (total energy for the live |dE/E| readout)
  * initial state  <- src.data_loader.load_solar_system (live mode)
  * replay         <- data/cache/marco2_trajectory.npz (precomputed trajectory)

Two operating modes
-------------------
  live   : integrates in real time, one engine step per frame (steps-per-frame
           and integrator are user-controllable -- great for *demonstrating*
           symplectic vs. non-symplectic stability live).
  replay : plays back the precomputed marco2 trajectory frame by frame.

The render layer only ever consumes state (pos[N,3], names, mass). The z axis
is ignored (Solar System is ~planar); we project (x, y) -> screen.

It also runs HEADLESS: with mode="headless" it renders N frames to an offscreen
Surface and writes PNG(s) (and a GIF if Pillow is available) without a display,
so a representative frame can be captured for the README on a server.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

# --- Make `src` importable whether run as a module or a loose script. --------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.diagnostics import total_energy
from src.forces import accelerations
from src.integrators import INTEGRATORS, get_integrator
from src.units import G as G_DEFAULT

# ===========================================================================
# THEME -- a single source of truth for the visual identity.
# Tone: serious / instrument-grade. A mission-control telemetry feel rather
# than an arcade. Cold cyan UI accents over a deep blue-black void.
# ===========================================================================
THEME = {
    "bg_top": (5, 6, 12),          # deep space, slightly blue
    "bg_bottom": (9, 12, 26),      # subtle vertical gradient
    "star_dim": (120, 130, 160),
    "star_bright": (220, 228, 245),
    "ui_accent": (90, 209, 230),   # cold cyan -- HUD lines / values
    "ui_dim": (120, 140, 165),     # secondary text
    "ui_text": (210, 222, 238),    # primary text
    "ui_warn": (255, 150, 90),     # warnings / drift over budget
    "ui_good": (120, 220, 160),    # in-budget drift
    "panel": (10, 14, 26),         # HUD panel fill
    "panel_edge": (40, 60, 90),    # HUD panel border
    "trail_blend": (8, 10, 18),    # color trails fade toward (not pure black)
}

# Per-body display colors (plausible, not photoreal) and a relative visual size
# rank. Disks are sized by log of mass with a generous minimum so nothing is
# sub-pixel; real radii would make planets invisible next to the Sun.
BODY_STYLE = {
    "Sun":     {"color": (255, 220, 120), "glow": (255, 180, 60),  "base": 14.0},
    "Mercury": {"color": (170, 165, 160), "glow": (120, 118, 112), "base": 3.2},
    "Venus":   {"color": (226, 199, 142), "glow": (150, 128, 88),  "base": 4.6},
    "Earth":   {"color": (90, 150, 230),  "glow": (60, 110, 200),  "base": 4.8},
    "Mars":    {"color": (210, 110, 75),  "glow": (150, 70, 50),   "base": 4.0},
    "Jupiter": {"color": (214, 184, 145), "glow": (150, 120, 80),  "base": 9.0},
    "Saturn":  {"color": (224, 198, 130), "glow": (160, 135, 80),  "base": 8.0},
    "Uranus":  {"color": (150, 214, 220), "glow": (90, 150, 160),  "base": 6.0},
    "Neptune": {"color": (95, 130, 225),  "glow": (60, 90, 170),   "base": 6.0},
}
_DEFAULT_STYLE = {"color": (200, 200, 200), "glow": (120, 120, 120), "base": 4.0}

# Trail length (number of past samples kept) and minimum clickable disk radius.
# Kept modest so fast inner planets don't weave a dense "web"; long enough that
# slow outer planets still show a clean arc.
TRAIL_MAX = 520
MIN_DISK_R = 2.5

# Two canonical "framings": inner planets vs. the full system, in AU half-width.
VIEW_INNER_AU = 1.9      # comfortably contains Mars (~1.5 AU)
VIEW_FULL_AU = 32.0      # contains Neptune (~30 AU)

# Star field reproducibility.
STAR_SEED = 20260614
N_STARS = 240


# ===========================================================================
# Small geometry / color helpers.
# ===========================================================================
def _lerp_color(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _disk_radius(name, mass_i, scale_zoom):
    """Visual disk radius in pixels for a body, gently growing with zoom."""
    style = BODY_STYLE.get(name, _DEFAULT_STYLE)
    base = style["base"]
    # A whisper of zoom dependence so discs feel anchored when you scroll in,
    # but clamped so the Sun never eats the screen.
    r = base * (1.0 + 0.12 * math.log10(max(scale_zoom, 1e-3) + 1.0))
    return max(MIN_DISK_R, r)


# ===========================================================================
# Trajectory source abstractions. Both expose: names, mass, step()->pos[N,3],
# time(), and (live only) the diagnostics needed for the energy readout.
# ===========================================================================
class LiveSource:
    """Drives the engine in real time. One `advance()` = `substeps` engine steps."""

    kind = "live"

    def __init__(self, dt=1e-3, integrator_name="leapfrog", softening=0.0,
                 G=G_DEFAULT, allow_network=False):
        from src.data_loader import load_solar_system

        state, meta = load_solar_system(allow_network=allow_network, verbose=False)
        self.names = list(meta["names"])
        self.approximate = bool(meta["approximate"])
        self.source_label = meta["source"]
        self.mass = state.mass.copy()
        self._pos0 = state.pos.copy()
        self._vel0 = state.vel.copy()
        self.pos = state.pos.copy()
        self.vel = state.vel.copy()

        self.G = G
        self.softening = softening
        self.dt = dt
        self.integrator_name = integrator_name
        self._integrator = get_integrator(integrator_name)

        self.t = 0.0
        self.E0 = total_energy(self.pos, self.vel, self.mass, self.G, self.softening)

    # -- physics callback handed to the integrator (engine owns the force law) --
    def _accel(self, p):
        return accelerations(p, self.mass, self.G, self.softening)

    def set_integrator(self, name):
        self.integrator_name = name
        self._integrator = get_integrator(name)

    def reset(self):
        self.pos = self._pos0.copy()
        self.vel = self._vel0.copy()
        self.t = 0.0
        self.E0 = total_energy(self.pos, self.vel, self.mass, self.G, self.softening)

    def advance(self, substeps):
        for _ in range(substeps):
            self.pos, self.vel = self._integrator.step(
                self.pos, self.vel, self.mass, self.dt, self._accel
            )
            self.t += self.dt

    def current_positions(self):
        return self.pos

    def time(self):
        return self.t

    def energy_drift(self):
        E = total_energy(self.pos, self.vel, self.mass, self.G, self.softening)
        return abs(E - self.E0) / abs(self.E0)


class ReplaySource:
    """Plays back a precomputed trajectory .npz (times, positions[T,N,3], ...)."""

    kind = "replay"

    def __init__(self, npz_path):
        data = np.load(npz_path, allow_pickle=True)
        self.times = np.asarray(data["times"], dtype=float)
        self.positions = np.asarray(data["positions"], dtype=float)  # [T, N, 3]
        self.mass = np.asarray(data["mass"], dtype=float)
        self.names = [str(s) for s in data["names"]]
        self.energy = np.asarray(data["energy"], dtype=float)
        self.dt = float(data["dt"]) if "dt" in data.files else float(
            np.mean(np.diff(self.times)) if len(self.times) > 1 else 0.0
        )
        self.integrator_name = "leapfrog (precomputed)"
        self.approximate = False
        self.source_label = "replay"

        self.E0 = self.energy[0]
        self._T = self.positions.shape[0]
        self._frac = 0.0  # fractional index into the trajectory

    def set_integrator(self, name):
        pass  # replay is fixed; ignored gracefully

    def reset(self):
        self._frac = 0.0

    def advance(self, substeps):
        self._frac += substeps
        if self._frac >= self._T:
            self._frac = self._frac % self._T  # loop the replay

    def _idx(self):
        return int(self._frac) % self._T

    def current_positions(self):
        return self.positions[self._idx()]

    def time(self):
        return float(self.times[self._idx()])

    def energy_drift(self):
        return abs(self.energy[self._idx()] - self.E0) / abs(self.E0)


# ===========================================================================
# Camera: AU <-> pixels with zoom & pan. The Sun (index 0) is the focus.
# ===========================================================================
class Camera:
    def __init__(self, width, height, half_au):
        self.w = width
        self.h = height
        self.set_half_au(half_au)
        self.offset = np.zeros(2)  # pan in AU
        self.focus = np.zeros(2)   # world point kept centered (Sun)

    def set_half_au(self, half_au):
        self.half_au = float(half_au)
        # px per AU so that `half_au` spans half the smaller screen dimension.
        self.ppa = (min(self.w, self.h) * 0.5) / self.half_au

    def zoom(self, factor):
        self.set_half_au(self.half_au / factor)

    def world_to_screen(self, xy):
        """xy : [...,2] AU world -> [...,2] pixel coords."""
        rel = (xy - self.focus - self.offset) * self.ppa
        sx = self.w * 0.5 + rel[..., 0]
        sy = self.h * 0.5 - rel[..., 1]  # flip y (screen grows downward)
        return np.stack([sx, sy], axis=-1)

    @property
    def zoom_level(self):
        return self.ppa


# ===========================================================================
# Background: static seeded star field + faint gradient. Built once.
# ===========================================================================
def _build_background(pygame, width, height):
    surf = pygame.Surface((width, height))
    # Vertical gradient.
    top, bot = THEME["bg_top"], THEME["bg_bottom"]
    for y in range(height):
        t = y / max(1, height - 1)
        pygame.draw.line(surf, _lerp_color(top, bot, t), (0, y), (width, y))

    rng = np.random.default_rng(STAR_SEED)
    xs = rng.integers(0, width, N_STARS)
    ys = rng.integers(0, height, N_STARS)
    bright = rng.random(N_STARS)
    for x, y, b in zip(xs, ys, bright):
        if b > 0.93:
            c = THEME["star_bright"]
            r = 2
        elif b > 0.7:
            c = _lerp_color(THEME["star_dim"], THEME["star_bright"], 0.6)
            r = 1
        else:
            c = THEME["star_dim"]
            r = 1
        # Dim each star a touch by mixing with the local-ish background.
        c = _lerp_color(THEME["bg_bottom"], c, 0.35 + 0.65 * b)
        if r == 1:
            surf.set_at((int(x), int(y)), c)
        else:
            pygame.draw.circle(surf, c, (int(x), int(y)), r)
    return surf


# ===========================================================================
# Soft glowing disk (anti-aliased), cached per (color, radius).
# ===========================================================================
def _make_glow_disk(pygame, color, glow, radius):
    """Return a Surface with a soft glow halo and a crisp core disk."""
    R = int(math.ceil(radius))
    halo = max(R * 3, R + 6)
    size = halo * 2 + 2
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    cx = cy = size // 2

    # Glow: a few translucent rings, fading outward.
    steps = 7
    for i in range(steps, 0, -1):
        frac = i / steps
        rr = int(R + (halo - R) * frac)
        alpha = int(60 * (1.0 - frac) ** 2)
        if alpha <= 0:
            continue
        pygame.draw.circle(surf, (*glow, alpha), (cx, cy), rr)

    # Core disk, drawn AA via a 4x supersample then smoothscale-down.
    ss = 4
    core = pygame.Surface((R * 2 * ss + 4, R * 2 * ss + 4), pygame.SRCALPHA)
    pygame.draw.circle(core, (*color, 255), (R * ss + 2, R * ss + 2), R * ss)
    # subtle highlight for a lit sphere feel
    hi = _lerp_color(color, (255, 255, 255), 0.45)
    pygame.draw.circle(
        core, (*hi, 160),
        (int(R * ss * 0.7) + 2, int(R * ss * 0.7) + 2),
        max(1, int(R * ss * 0.4)),
    )
    core = pygame.transform.smoothscale(core, (R * 2 + 1, R * 2 + 1))
    surf.blit(core, (cx - R, cy - R))
    return surf


# ===========================================================================
# The visualization application.
# ===========================================================================
class Visualization:
    SPEED_LEVELS = [1, 2, 5, 10, 20, 40, 80, 160, 320]
    INTEGRATOR_CYCLE = ["euler", "semi_implicit_euler", "leapfrog", "rk4"]

    def __init__(self, source, width=1280, height=800, headless=False,
                 start_view="inner"):
        import pygame  # imported here so the module imports without pygame
        self.pygame = pygame
        self.source = source
        self.width = width
        self.height = height
        self.headless = headless

        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        try:
            pygame.font.init()
        except Exception:
            pass

        if headless:
            self.screen = pygame.Surface((width, height))
        else:
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("N-Body  .  Solar System  .  space-grade")

        self.bg = _build_background(pygame, width, height)

        half = VIEW_INNER_AU if start_view == "inner" else VIEW_FULL_AU
        self.view_mode = start_view
        self.camera = Camera(width, height, half)

        self.font = self._load_font(15)
        self.font_small = self._load_font(12)
        self.font_big = self._load_font(19)

        # Per-body trail buffers (lists of AU [x,y]).
        self.trails = [[] for _ in self.source.names]

        # Cache for glow disks keyed by (name, int radius).
        self._disk_cache = {}

        # Controls / state.
        self.paused = False
        self.show_trails = True
        self.show_labels = True
        self.show_help = False
        self.speed_idx = 4 if source.kind == "live" else 2  # substeps multiplier
        self.clock = pygame.time.Clock()
        self.running = True

        self.sun_idx = self.source.names.index("Sun") if "Sun" in self.source.names else 0

    def _load_font(self, size):
        pygame = self.pygame
        for name in ("Consolas", "DejaVu Sans Mono", "Menlo", "Courier New"):
            try:
                path = pygame.font.match_font(name)
                if path:
                    return pygame.font.Font(path, size)
            except Exception:
                continue
        return pygame.font.Font(None, size + 2)

    # -- substeps per rendered frame (time speed) --
    @property
    def substeps(self):
        return self.SPEED_LEVELS[self.speed_idx]

    def _disk(self, name, radius):
        key = (name, int(round(radius)))
        if key not in self._disk_cache:
            style = BODY_STYLE.get(name, _DEFAULT_STYLE)
            self._disk_cache[key] = _make_glow_disk(
                self.pygame, style["color"], style["glow"], radius
            )
        return self._disk_cache[key]

    # ----------------------------------------------------------------------
    # Update: advance the engine and append to trails. NO physics here.
    # ----------------------------------------------------------------------
    def update(self):
        if not self.paused:
            self.source.advance(self.substeps)
        pos = self.source.current_positions()
        for i in range(len(self.source.names)):
            tr = self.trails[i]
            tr.append((pos[i, 0], pos[i, 1]))
            if len(tr) > TRAIL_MAX:
                del tr[0:len(tr) - TRAIL_MAX]

    def _toggle_view(self):
        if self.view_mode == "inner":
            self.view_mode = "full"
            self.camera.set_half_au(VIEW_FULL_AU)
        else:
            self.view_mode = "inner"
            self.camera.set_half_au(VIEW_INNER_AU)
        self.camera.offset[:] = 0.0

    def _cycle_integrator(self):
        cur = getattr(self.source, "integrator_name", "leapfrog")
        if cur in self.INTEGRATOR_CYCLE:
            nxt = self.INTEGRATOR_CYCLE[
                (self.INTEGRATOR_CYCLE.index(cur) + 1) % len(self.INTEGRATOR_CYCLE)
            ]
        else:
            nxt = self.INTEGRATOR_CYCLE[0]
        self.source.set_integrator(nxt)

    def _clear_trails(self):
        self.trails = [[] for _ in self.source.names]

    # ----------------------------------------------------------------------
    # Event handling (keyboard / mouse) -- live interaction only.
    # ----------------------------------------------------------------------
    def handle_events(self):
        pygame = self.pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                self._on_key(event.key)
            elif event.type == pygame.MOUSEWHEEL:
                self.camera.zoom(1.15 ** event.y)
            elif event.type == pygame.MOUSEMOTION and event.buttons[0]:
                dx, dy = event.rel
                self.camera.offset[0] -= dx / self.camera.ppa
                self.camera.offset[1] += dy / self.camera.ppa

    def _on_key(self, key):
        pygame = self.pygame
        if key in (pygame.K_ESCAPE, pygame.K_q):
            self.running = False
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.speed_idx = min(self.speed_idx + 1, len(self.SPEED_LEVELS) - 1)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.speed_idx = max(self.speed_idx - 1, 0)
        elif key == pygame.K_i:
            self._cycle_integrator()
        elif key == pygame.K_v:
            self._toggle_view()
        elif key == pygame.K_t:
            self.show_trails = not self.show_trails
        elif key == pygame.K_l:
            self.show_labels = not self.show_labels
        elif key in (pygame.K_h, pygame.K_SLASH):
            self.show_help = not self.show_help
        elif key == pygame.K_r:
            self.source.reset()
            self._clear_trails()
        elif key == pygame.K_c:
            self._clear_trails()

    # ----------------------------------------------------------------------
    # Drawing.
    # ----------------------------------------------------------------------
    def _draw_trail(self, idx):
        pygame = self.pygame
        tr = self.trails[idx]
        if len(tr) < 2:
            return
        pts = np.array(tr)                      # [M, 2] AU
        scr = self.camera.world_to_screen(pts)  # [M, 2] px
        name = self.source.names[idx]
        base = BODY_STYLE.get(name, _DEFAULT_STYLE)["color"]
        M = len(scr)
        stride = 1 if M < 360 else 2
        for j in range(0, M - stride, stride):
            frac = j / M  # 0 oldest .. ~1 newest
            # Ease-in fade so the head reads bright and the tail melts away.
            col = _lerp_color(THEME["trail_blend"], base, 0.05 + 0.9 * frac * frac)
            x1, y1 = scr[j]
            x2, y2 = scr[j + stride]
            if (x1 < -50 and x2 < -50) or (x1 > self.width + 50 and x2 > self.width + 50):
                continue
            pygame.draw.aaline(self.screen, col, (x1, y1), (x2, y2))

    def _draw_bodies(self, pos_screen, pos_world):
        pygame = self.pygame
        for i, name in enumerate(self.source.names):
            sx, sy = pos_screen[i]
            if not (-60 <= sx <= self.width + 60 and -60 <= sy <= self.height + 60):
                continue
            r = _disk_radius(name, self.source.mass[i], self.camera.zoom_level)
            disk = self._disk(name, r)
            rect = disk.get_rect(center=(int(sx), int(sy)))
            self.screen.blit(disk, rect)
            if self.show_labels and name != "Sun":
                lbl = self.font_small.render(name, True, THEME["ui_text"])
                self.screen.blit(lbl, (int(sx) + int(r) + 4, int(sy) - 6))
            elif self.show_labels and name == "Sun":
                lbl = self.font_small.render("Sun", True, THEME["ui_warn"])
                self.screen.blit(lbl, (int(sx) + int(r) + 4, int(sy) - 6))

    def _text(self, s, x, y, font=None, color=None):
        font = font or self.font
        color = color or THEME["ui_text"]
        self.screen.blit(font.render(s, True, color), (x, y))

    def _draw_hud(self, fps):
        pygame = self.pygame
        src = self.source

        # --- top-left telemetry panel ---
        pad = 12
        lines = []
        lines.append(("ELAPSED", f"{src.time():9.2f} yr"))
        integ = getattr(src, "integrator_name", "n/a")
        lines.append(("INTEGRATOR", integ))
        lines.append(("dt", f"{src.dt:.1e} yr"))
        lines.append(("SPEED", f"x{self.substeps}  ({self.substeps} steps/frame)"))
        lines.append(("FPS", f"{fps:5.1f}"))

        drift = src.energy_drift()
        drift_col = THEME["ui_good"] if drift < 1e-3 else THEME["ui_warn"]

        panel_w = 320
        panel_h = pad * 2 + len(lines) * 22 + 30
        self._panel(8, 8, panel_w, panel_h)

        y = 8 + pad
        self._text("TELEMETRY", 8 + pad, y, self.font_big, THEME["ui_accent"])
        y += 30
        for k, v in lines:
            self._text(f"{k:<11}", 8 + pad, y, self.font, THEME["ui_dim"])
            self._text(str(v), 8 + pad + 118, y, self.font, THEME["ui_text"])
            y += 22

        # energy drift line, highlighted
        self._text("|dE/E0|", 8 + pad, y, self.font, THEME["ui_dim"])
        self._text(f"{drift:.2e}", 8 + pad + 118, y, self.font, drift_col)

        # --- bottom-left mode + source flags ---
        mode_txt = f"MODE  {src.kind.upper()}   VIEW  {self.view_mode.upper()}"
        self._text(mode_txt, 12, self.height - 44, self.font_small, THEME["ui_dim"])
        if getattr(src, "approximate", False):
            self._text("state: APPROXIMATE J2000 (offline fallback)",
                       12, self.height - 26, self.font_small, THEME["ui_warn"])
        else:
            self._text(f"state source: {getattr(src, 'source_label', '?')}",
                       12, self.height - 26, self.font_small, THEME["ui_dim"])

        if self.paused:
            self._text("|| PAUSED", self.width - 110, 16, self.font_big,
                       THEME["ui_warn"])

        # --- controls hint / overlay ---
        if self.show_help:
            self._draw_help()
        else:
            self._text("[H] controls", self.width - 130, self.height - 26,
                       self.font_small, THEME["ui_dim"])

    def _panel(self, x, y, w, h):
        pygame = self.pygame
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        s.fill((*THEME["panel"], 205))
        self.screen.blit(s, (x, y))
        pygame.draw.rect(self.screen, THEME["panel_edge"], (x, y, w, h), 1)
        # accent corner ticks
        pygame.draw.line(self.screen, THEME["ui_accent"], (x, y), (x + 14, y), 2)
        pygame.draw.line(self.screen, THEME["ui_accent"], (x, y), (x, y + 14), 2)

    def _draw_help(self):
        rows = [
            ("SPACE", "pause / resume"),
            ("+ / -", "faster / slower time"),
            ("I", "cycle integrator (euler->symplectic->leapfrog->rk4)"),
            ("V", "toggle inner / full system view"),
            ("T", "toggle trails"),
            ("L", "toggle labels"),
            ("C", "clear trails"),
            ("R", "reset simulation"),
            ("scroll", "zoom    drag: pan"),
            ("ESC / Q", "quit"),
        ]
        w, h = 470, 30 + len(rows) * 22 + 16
        x = (self.width - w) // 2
        y = (self.height - h) // 2
        self._panel(x, y, w, h)
        self._text("CONTROLS", x + 16, y + 12, self.font_big, THEME["ui_accent"])
        yy = y + 42
        for k, v in rows:
            self._text(k, x + 16, yy, self.font, THEME["ui_accent"])
            self._text(v, x + 120, yy, self.font, THEME["ui_text"])
            yy += 22

    def draw(self, fps):
        self.screen.blit(self.bg, (0, 0))
        pos_world = self.source.current_positions()[:, :2]  # [N,2] AU
        if self.show_trails:
            for i in range(len(self.source.names)):
                self._draw_trail(i)
        pos_screen = self.camera.world_to_screen(pos_world)
        self._draw_bodies(pos_screen, pos_world)
        self._draw_hud(fps)
        if not self.headless:
            self.pygame.display.flip()

    # ----------------------------------------------------------------------
    # Interactive main loop.
    # ----------------------------------------------------------------------
    def run(self, target_fps=60):
        while self.running:
            self.handle_events()
            self.update()
            self.draw(self.clock.get_fps())
            self.clock.tick(target_fps)
        self.pygame.quit()

    # ----------------------------------------------------------------------
    # Headless capture: render N frames offscreen, save PNG(s) + optional GIF.
    # ----------------------------------------------------------------------
    def capture(self, n_frames, substeps=None, out_png=None, gif_path=None,
                gif_every=4, warmup=0):
        pygame = self.pygame
        if substeps is not None:
            # find closest speed level >= requested, else use raw via override
            self.speed_idx = min(
                range(len(self.SPEED_LEVELS)),
                key=lambda k: abs(self.SPEED_LEVELS[k] - substeps),
            )
        frames = []
        for f in range(warmup + n_frames):
            self.update()
            self.draw(60.0)
            if f >= warmup and gif_path and (f - warmup) % gif_every == 0:
                arr = pygame.surfarray.array3d(self.screen)  # [W,H,3]
                frames.append(np.transpose(arr, (1, 0, 2)).copy())
        if out_png:
            os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
            pygame.image.save(self.screen, out_png)
        if gif_path and frames:
            self._save_gif(frames, gif_path)
        self.pygame.quit()
        return out_png, (gif_path if gif_path else None)

    @staticmethod
    def _save_gif(frames, gif_path):
        try:
            from PIL import Image
        except Exception:
            print("[render] Pillow not available; skipping GIF.")
            return
        os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
        imgs = [Image.fromarray(fr) for fr in frames]
        imgs[0].save(
            gif_path, save_all=True, append_images=imgs[1:],
            duration=60, loop=0, optimize=True,
        )
        print(f"[render] saved GIF: {gif_path} ({len(imgs)} frames)")


# ===========================================================================
# Factory helpers used by the runner script.
# ===========================================================================
def make_source(mode, npz_path=None, dt=1e-3, integrator="leapfrog",
                allow_network=False):
    """Build a trajectory source, falling back live<->replay gracefully."""
    if mode == "replay":
        if npz_path and os.path.exists(npz_path):
            return ReplaySource(npz_path)
        print(f"[render] replay cache not found ({npz_path}); using LIVE mode.")
    return LiveSource(dt=dt, integrator_name=integrator, allow_network=allow_network)
