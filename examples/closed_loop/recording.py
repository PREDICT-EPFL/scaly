"""Record the closed-loop examples for Foxglove: the scene, the applied controls and the solver telemetry."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from foxglove import Channel, Context, open_mcap
from foxglove.channels import FrameTransformsChannel, SceneUpdateChannel
from foxglove.messages import (
  ArrowPrimitive,
  Color,
  CubePrimitive,
  FrameTransform,
  FrameTransforms,
  LinePrimitive,
  LinePrimitiveLineType,
  Point3,
  Pose,
  Quaternion,
  SceneEntity,
  SceneUpdate,
  SpherePrimitive,
  TextPrimitive,
  Timestamp,
  Vector3,
)
from pydantic import BaseModel

from scaly import SolverStats

type Point = Sequence[float] | np.ndarray


class RunMetadata(BaseModel):
  problem: str
  solver: str
  dt: float


class ControlState(BaseModel):
  step: int
  time_s: float
  entity_id: str
  applied: list[float]
  desired: list[float] = []


class ScalarTelemetry(BaseModel):
  step: int
  time_s: float
  success: bool
  solver_time_ms: float
  fe_time_ms: float
  objective: float
  constraint_margin: float | None = None
  scalars: dict[str, float]


class Recorder:
  """One episode in an MCAP file, each message stamped with the simulated time of its step.

  The layouts in this directory read `/scene`, `/scene/static`, `/scene/horizon`, `/tf`,
  `/control`, `/telemetry` and `/run/metadata`.
  """

  def __init__(self, path: Path, problem: str, dt: float, center: Point = (0.0, 0.0, 0.0)):
    self.dt = dt
    self.context = Context()
    self.writer = open_mcap(path, allow_overwrite=True, context=self.context)
    self.json: dict[str, Channel] = {}
    self.scenes: dict[str, SceneUpdateChannel] = {}
    self.tf = FrameTransformsChannel("/tf", context=self.context)
    self.log("/run/metadata", 0, RunMetadata(problem=problem, solver="ipopt", dt=dt))
    # Shift the scene so that the 3D panel, which looks at the origin, sees its middle.
    self.tf.log(FrameTransforms(transforms=[_frame(0.0, "world", "scene", -np.asarray(center, dtype=float))]), log_time=0)

  def log(self, topic: str, step: int, message: BaseModel) -> None:
    if topic not in self.json:
      self.json[topic] = Channel(topic, schema=type(message).model_json_schema(), message_encoding="json", context=self.context)
    self.json[topic].log(message.model_dump(mode="json"), log_time=self._ns(step))

  def scene(self, step: int, update: SceneUpdate, *, topic: str = "/scene", frames: Sequence[FrameTransform] = ()) -> None:
    """Log a scene, after the frames it is drawn in so that it never shows the previous step's pose."""
    if frames:
      self.tf.log(FrameTransforms(transforms=list(frames)), log_time=self._ns(step))
    if topic not in self.scenes:
      self.scenes[topic] = SceneUpdateChannel(topic, context=self.context)
    self.scenes[topic].log(update, log_time=self._ns(step))

  def control(self, step: int, entity_id: str, applied: Point, desired: Point = ()) -> None:
    message = ControlState(
      step=step, time_s=step * self.dt, entity_id=entity_id, applied=list(map(float, applied)), desired=list(map(float, desired))
    )
    self.log("/control", step, message)

  def telemetry(self, step: int, stats: SolverStats, *, constraint_margin: float | None = None, **scalars: float) -> None:
    message = ScalarTelemetry(
      step=step,
      time_s=step * self.dt,
      success=stats.to_solver_status().ok,
      solver_time_ms=1000.0 * stats.t_total,
      fe_time_ms=1000.0 * stats.t_fe,
      objective=stats.obj,
      constraint_margin=constraint_margin,
      scalars={
        "iterations": float(stats.iter),
        "qp_or_solver_time_ms": 1000.0 * (stats.t_qp + stats.t_solver),
        "glue_time_ms": 1000.0 * stats.t_glue,
        **{name: float(value) for name, value in scalars.items()},
      },
    )
    self.log("/telemetry", step, message)

  def _ns(self, step: int) -> int:
    return round(step * self.dt * 1_000_000_000)

  def __enter__(self) -> Self:
    return self

  def __exit__(self, *_) -> None:
    self.writer.close()


def _timestamp(time_s: float) -> Timestamp:
  nanoseconds = round(time_s * 1_000_000_000)
  return Timestamp(sec=nanoseconds // 1_000_000_000, nsec=nanoseconds % 1_000_000_000)


def _color(rgb: tuple[float, float, float], alpha: float = 1.0) -> Color:
  return Color(r=rgb[0], g=rgb[1], b=rgb[2], a=alpha)


IDENTITY = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)


def _yaw_quaternion(yaw: float) -> Quaternion:
  return Quaternion(x=0.0, y=0.0, z=float(np.sin(0.5 * yaw)), w=float(np.cos(0.5 * yaw)))


def _frame(time_s: float, parent: str, child: str, translation: Point, rotation: Quaternion = IDENTITY) -> FrameTransform:
  x, y, z = map(float, translation)
  return FrameTransform(
    timestamp=_timestamp(time_s), parent_frame_id=parent, child_frame_id=child, translation=Vector3(x=x, y=y, z=z), rotation=rotation
  )


def _strip(points: np.ndarray, thickness: float, color: Color, *, loop: bool = False) -> LinePrimitive:
  return LinePrimitive(
    type=LinePrimitiveLineType.LineLoop if loop else LinePrimitiveLineType.LineStrip,
    thickness=thickness,
    points=[Point3(x=float(x), y=float(y), z=float(z)) for x, y, z in points],
    color=color,
  )


def _flat(xy: np.ndarray, z: float) -> np.ndarray:
  return np.column_stack([xy, np.full(len(xy), z)])


def _sphere(center: Point, size: float, color: Color) -> SpherePrimitive:
  x, y, z = map(float, center)
  return SpherePrimitive(pose=Pose(position=Vector3(x=x, y=y, z=z), orientation=IDENTITY), size=Vector3(x=size, y=size, z=size), color=color)


def _vector_arrow(origin: Point, vector: Point, color: Color, *, scale: float, shaft_diameter: float) -> list[ArrowPrimitive]:
  """An arrow `scale * |vector|` long from `origin` along `vector`, or none when it would have no length."""
  values = np.asarray(vector, dtype=np.float64)
  length = scale * float(np.linalg.norm(values))
  if length < 1e-9:
    return []
  # Arrows point along their pose's +X axis, so rotate +X onto the vector.
  direction = values / np.linalg.norm(values)
  axis = np.array([0.0, -direction[2], direction[1]])
  norm = float(np.linalg.norm(axis))
  if norm < 1e-12:
    orientation = IDENTITY if direction[0] > 0.0 else Quaternion(x=0.0, y=0.0, z=1.0, w=0.0)
  else:
    half = 0.5 * float(np.arccos(np.clip(direction[0], -1.0, 1.0)))
    axis = axis * (float(np.sin(half)) / norm)
    orientation = Quaternion(x=float(axis[0]), y=float(axis[1]), z=float(axis[2]), w=float(np.cos(half)))
  x, y, z = map(float, origin)
  return [
    ArrowPrimitive(
      pose=Pose(position=Vector3(x=x, y=y, z=z), orientation=orientation),
      shaft_length=0.75 * length,
      shaft_diameter=shaft_diameter,
      head_length=0.25 * length,
      head_diameter=2.0 * shaft_diameter,
      color=color,
    )
  ]


# Chain of masses: the fixed anchor, the actuated end mass and the masses between them get a colour each.
CHAIN_COLORS = {
  "link": (0.20, 0.72, 0.95),
  "mass": (1.00, 0.48, 0.10),
  "anchor": (0.55, 0.58, 0.62),
  "end": (0.96, 0.26, 0.21),
  "control": (0.18, 0.80, 0.44),
  "trail": (0.60, 0.62, 0.70),
  "plan": (0.95, 0.20, 0.70),
  "reference": (0.95, 0.80, 0.20),
}
CHAIN_RADIUS = 0.08


def chain_scene(time_s: float, masses: np.ndarray, trail: np.ndarray, control: np.ndarray | None) -> SceneUpdate:
  """The chain through its masses, from the anchor to the larger end mass, and the path of the end mass so far.

  The control is the end mass's velocity, drawn as an arrow 0.6 m long per unit command.
  """
  spheres = []
  for index, point in enumerate(masses):
    role = "anchor" if index == 0 else ("end" if index == len(masses) - 1 else "mass")
    spheres.append(_sphere(point, 2 * CHAIN_RADIUS * (1.4 if role == "end" else 1.0), _color(CHAIN_COLORS[role])))
  arrows = (
    [] if control is None else _vector_arrow(masses[-1], control, _color(CHAIN_COLORS["control"]), scale=0.6, shaft_diameter=0.5 * CHAIN_RADIUS)
  )
  timestamp = _timestamp(time_s)
  entities = [
    SceneEntity(
      timestamp=timestamp,
      frame_id="scene",
      id="chain",
      lines=[_strip(masses, 0.4 * CHAIN_RADIUS, _color(CHAIN_COLORS["link"]))],
      spheres=spheres,
      arrows=arrows,
    )
  ]
  if len(trail) > 1:
    entities.append(
      SceneEntity(
        timestamp=timestamp, frame_id="scene", id="chain/trail", lines=[_strip(trail, 0.25 * CHAIN_RADIUS, _color(CHAIN_COLORS["trail"], 0.7))]
      )
    )
  return SceneUpdate(entities=entities)


def chain_plan_scene(time_s: float, plan: np.ndarray) -> SceneUpdate:
  """The planned chain at every node of the horizon, faint, and the path the plan takes the end mass along."""
  rgb = CHAIN_COLORS["plan"]
  lines = [_strip(node, 0.02, _color(rgb, 0.25)) for node in plan]
  lines.append(_strip(plan[:, -1], 0.04, _color(rgb, 0.9)))
  return SceneUpdate(entities=[SceneEntity(timestamp=_timestamp(time_s), frame_id="scene", id="chain/plan", lines=lines)])


def chain_reference_scene(reference: Point) -> SceneUpdate:
  x, y, z = map(float, reference)
  rgb = CHAIN_COLORS["reference"]
  label = TextPrimitive(
    pose=Pose(position=Vector3(x=x, y=y, z=z + 3 * CHAIN_RADIUS), orientation=IDENTITY),
    billboard=True,
    font_size=12.0,
    scale_invariant=True,
    color=_color(rgb),
    text=f"end-mass reference (x={x:.2f})",
  )
  entity = SceneEntity(
    timestamp=_timestamp(0.0),
    frame_id="scene",
    id="chain/reference/end-mass reference",
    spheres=[_sphere((x, y, z), 3 * CHAIN_RADIUS, _color(rgb, 0.4))],
    texts=[label],
  )
  return SceneUpdate(entities=[entity])


# Cars: one colour per car, shaded toward green under drive and red under braking for the race car.
CAR_COLORS = (
  (0.12, 0.47, 0.87),
  (0.89, 0.24, 0.20),
  (0.18, 0.63, 0.31),
  (0.76, 0.22, 0.78),
  (0.85, 0.73, 0.15),
  (0.20, 0.74, 0.78),
  (0.95, 0.55, 0.15),
  (0.55, 0.40, 0.85),
)
APPLIED_COLOR = (0.08, 0.08, 0.08)
ACCEL_COLOR = (0.15, 0.80, 0.30)
BRAKE_COLOR = (0.90, 0.15, 0.15)
WHEEL_COLOR = (0.10, 0.10, 0.12)


@dataclass(frozen=True)
class CarShape:
  """How to draw a car, in metres, and how to draw its control.

  `center_offset` is how far the body centre sits ahead of the recorded position. `safety_radius`
  is half the distance at which two cars touch, and `keep_out_radius` the larger disc the filter
  keeps clear, drawn fainter.

  A shape draws the control one of two ways. With `arrow_length`, the command (throttle, steering in
  [-1, 1]) is an arrow ahead of the car, the desired command in the car's colour and the applied one
  in black. With `wheelbase`, the command (drive force, steering angle in radians) turns the front
  wheels and shades the body; `max_throttle` scales the force.
  """

  length: float
  width: float
  height: float
  max_steer: float
  center_offset: float = 0.0
  safety_radius: float = 0.0
  keep_out_radius: float = 0.0
  max_throttle: float = 1.0
  arrow_length: float = 0.0
  wheelbase: float = 0.0


def _control_arrow(shape: CarShape, command: np.ndarray, color: Color, z: float) -> ArrowPrimitive:
  throttle = float(np.clip(command[0] / shape.max_throttle, -1.0, 1.0))
  heading = float(np.clip(command[1], -1.0, 1.0)) * shape.max_steer + (np.pi if throttle < 0.0 else 0.0)
  length = shape.arrow_length * (0.25 + 0.75 * abs(throttle))
  return ArrowPrimitive(
    pose=Pose(position=Vector3(x=0.0, y=0.0, z=z), orientation=_yaw_quaternion(heading)),
    shaft_length=0.75 * length,
    shaft_diameter=0.07 * shape.arrow_length,
    head_length=0.25 * length,
    head_diameter=0.18 * shape.arrow_length,
    color=color,
  )


def _circle(radius: float, color: Color) -> LinePrimitive:
  angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
  return _strip(_flat(radius * np.column_stack([np.cos(angles), np.sin(angles)]), 0.01), 0.06 * radius, color, loop=True)


def cars(
  time_s: float, ids: Sequence[str], history: np.ndarray, shape: CarShape, applied: np.ndarray | None = None, desired: np.ndarray | None = None
) -> tuple[list[FrameTransform], SceneUpdate]:
  """The frame `car/<id>` of each car, and the scene: each car drawn in its frame and its trail so far.

  `history` holds the pose `(x, y, yaw)` of every car at every step so far, the last row being now.
  """
  timestamp = _timestamp(time_s)
  frames, entities = [], []
  for index, (car_id, (x, y, yaw)) in enumerate(zip(ids, history[-1], strict=True)):
    frames.append(_frame(time_s, "scene", f"car/{car_id}", (x, y, 0.0), _yaw_quaternion(yaw)))
    rgb = CAR_COLORS[index]
    body_color, cubes, arrows = _color(rgb, 0.55), [], []
    lines = [_circle(radius, _color(rgb, alpha)) for radius, alpha in ((shape.safety_radius, 0.9), (shape.keep_out_radius, 0.35)) if radius]
    if applied is not None and shape.arrow_length:
      if desired is not None:
        arrows.append(_control_arrow(shape, desired[index], _color(rgb), shape.height + 0.05))
      arrows.append(_control_arrow(shape, applied[index], _color(APPLIED_COLOR), shape.height + 0.15))
    if applied is not None and shape.wheelbase:
      throttle = float(np.clip(applied[index][0] / shape.max_throttle, -1.0, 1.0))
      target = ACCEL_COLOR if throttle >= 0.0 else BRAKE_COLOR
      r, g, b = (base * (1.0 - abs(throttle)) + tip * abs(throttle) for base, tip in zip(rgb, target, strict=True))
      body_color = _color((r, g, b), 0.55)
      steer = float(np.clip(applied[index][1], -shape.max_steer, shape.max_steer))
      length, width, height = 0.20 * shape.length, 0.12 * shape.width, 0.30 * shape.height
      axle, half_track = shape.center_offset + 0.5 * shape.wheelbase, 0.5 * (shape.width - width)
      cubes = [
        CubePrimitive(
          pose=Pose(position=Vector3(x=axle, y=offset, z=0.5 * height), orientation=_yaw_quaternion(steer)),
          size=Vector3(x=length, y=width, z=height),
          color=_color(WHEEL_COLOR),
        )
        for offset in (-half_track, half_track)
      ]
    body = CubePrimitive(
      pose=Pose(position=Vector3(x=shape.center_offset, y=0.0, z=0.5 * shape.height), orientation=IDENTITY),
      size=Vector3(x=shape.length, y=shape.width, z=shape.height),
      color=body_color,
    )
    entities.append(
      SceneEntity(
        timestamp=timestamp, frame_id=f"car/{car_id}", frame_locked=True, id=f"car/{car_id}", cubes=[body, *cubes], lines=lines, arrows=arrows
      )
    )
    if len(history) > 1:
      trail = _strip(_flat(history[:, index, :2], 0.02), 0.02 * shape.length, _color(rgb, 0.7))
      entities.append(SceneEntity(timestamp=timestamp, frame_id="scene", id=f"trail/{car_id}", lines=[trail]))
  return frames, SceneUpdate(entities=entities)


# Race car track: (colour, cube size) per cone type, and (colour, height) per horizon line, raised
# apart so that the two lines never flicker through each other.
CONE_STYLES = {
  "blue": ((0.12, 0.35, 0.92), (0.25, 0.25, 0.32)),
  "yellow": ((0.95, 0.85, 0.12), (0.25, 0.25, 0.32)),
  "big_orange": ((1.0, 0.45, 0.05), (0.30, 0.30, 0.50)),
}
HORIZON_STYLES = {"reference": ((0.15, 0.80, 0.35), 0.06), "prediction": ((0.95, 0.20, 0.70), 0.10)}


def track_scene(center_line: np.ndarray, cones: np.ndarray) -> SceneUpdate:
  """The closed center line and one cube per cone. `cones` holds rows of (type, x, y)."""
  timestamp = _timestamp(0.0)
  line = _strip(_flat(center_line, 0.01), 0.12, Color(r=0.85, g=0.85, b=0.85, a=0.8), loop=True)
  entities = [SceneEntity(timestamp=timestamp, frame_id="scene", id="track/center_line", lines=[line])]
  for name, (rgb, (sx, sy, sz)) in CONE_STYLES.items():
    positions = cones[cones[:, 0] == name, 1:3].astype(float)
    cubes = [
      CubePrimitive(pose=Pose(position=Vector3(x=x, y=y, z=0.5 * sz), orientation=IDENTITY), size=Vector3(x=sx, y=sy, z=sz), color=_color(rgb))
      for x, y in positions
    ]
    entities.append(SceneEntity(timestamp=timestamp, frame_id="scene", id=f"track/cones/{name}", cubes=cubes))
  return SceneUpdate(entities=entities)


def horizon_scene(time_s: float, reference: np.ndarray, prediction: np.ndarray) -> SceneUpdate:
  """The reference and the predicted path over the horizon, from rows that start with (x, y)."""
  entities = []
  for name, path in (("reference", reference), ("prediction", prediction)):
    rgb, z = HORIZON_STYLES[name]
    line = _strip(_flat(path[:, :2], z), 0.06, _color(rgb))
    entities.append(SceneEntity(timestamp=_timestamp(time_s), frame_id="scene", id=f"horizon/{name}", lines=[line]))
  return SceneUpdate(entities=entities)


def arena_scene(size: float, margin: float) -> SceneUpdate:
  """The walls of a square arena, and inside them the square the wall barriers keep the car centres in."""
  corners = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
  lines = [
    _strip(_flat(size * corners, 0.0), 0.006 * size, Color(r=0.95, g=0.72, b=0.2, a=1.0), loop=True),
    _strip(_flat(margin + (size - 2 * margin) * corners, 0.005), 0.006 * size, Color(r=0.95, g=0.45, b=0.45, a=0.9), loop=True),
  ]
  return SceneUpdate(entities=[SceneEntity(timestamp=_timestamp(0.0), frame_id="scene", id="arena/bounds", lines=lines)])


# Furuta pendulum: the arm and the pendulum are the moving bodies, and the arm-angle bound gets its
# own colour so that an active bound is visible.
FURUTA_COLORS = {
  "base": (0.35, 0.38, 0.42),
  "shaft": (0.55, 0.58, 0.62),
  "arm": (0.20, 0.72, 0.95),
  "pendulum": (1.00, 0.48, 0.10),
  "tip": (0.96, 0.26, 0.21),
  "torque": (0.18, 0.80, 0.44),
  "trail": (0.60, 0.62, 0.70),
  "plan": (0.95, 0.20, 0.70),
  "limit": (0.90, 0.30, 0.30),
}
ARM_FRAME, PENDULUM_FRAME = "furuta/arm", "furuta/pendulum"


@dataclass(frozen=True)
class FurutaShape:
  """The pendulum's geometry in metres. `torque_scale` is metres of arrow per unit of torque."""

  arm_length: float
  pendulum_length: float
  torque_scale: float
  arm_limit: float
  base_radius: float = 0.05
  base_height: float = 0.04
  shaft_height: float = 0.06
  rod_diameter: float = 0.008
  tip_radius: float = 0.010

  @property
  def height(self) -> float:
    return self.base_height + self.shaft_height

  def tip(self, theta: float, phi: float) -> tuple[float, float, float]:
    """The free end of the pendulum, for the arm turned by `phi` and the pendulum by `theta` from upright."""
    along, across = self.pendulum_length * np.cos(theta), -self.pendulum_length * np.sin(theta)
    return (
      float(self.arm_length * np.cos(phi) - across * np.sin(phi)),
      float(self.arm_length * np.sin(phi) + across * np.cos(phi)),
      float(self.height + along),
    )


def _rod(length: float, axis: str, color: Color, diameter: float) -> CubePrimitive:
  position = Vector3(x=0.5 * length, y=0.0, z=0.0) if axis == "x" else Vector3(x=0.0, y=0.0, z=0.5 * length)
  size = Vector3(x=length, y=diameter, z=diameter) if axis == "x" else Vector3(x=diameter, y=diameter, z=length)
  return CubePrimitive(pose=Pose(position=position, orientation=IDENTITY), size=size, color=color)


def furuta_static_scene(shape: FurutaShape) -> SceneUpdate:
  """The base, the vertical shaft and the two arm-angle bounds."""
  base = CubePrimitive(
    pose=Pose(position=Vector3(x=0.0, y=0.0, z=0.5 * shape.base_height), orientation=IDENTITY),
    size=Vector3(x=2.0 * shape.base_radius, y=2.0 * shape.base_radius, z=shape.base_height),
    color=_color(FURUTA_COLORS["base"]),
  )
  shaft = CubePrimitive(
    pose=Pose(position=Vector3(x=0.0, y=0.0, z=shape.base_height + 0.5 * shape.shaft_height), orientation=IDENTITY),
    size=Vector3(x=2.5 * shape.rod_diameter, y=2.5 * shape.rod_diameter, z=shape.shaft_height),
    color=_color(FURUTA_COLORS["shaft"]),
  )
  reach = 1.25 * shape.arm_length
  limits = [
    _strip(
      np.array([(0.0, 0.0, shape.height), (reach * np.cos(angle), reach * np.sin(angle), shape.height)]),
      0.5 * shape.rod_diameter,
      _color(FURUTA_COLORS["limit"], 0.8),
    )
    for angle in (-shape.arm_limit, shape.arm_limit)
  ]
  return SceneUpdate(
    entities=[
      SceneEntity(timestamp=_timestamp(0.0), frame_id="scene", id="furuta/base", cubes=[base, shaft]),
      SceneEntity(timestamp=_timestamp(0.0), frame_id="scene", id="furuta/limits", lines=limits),
    ]
  )


def furuta(time_s: float, shape: FurutaShape, history: np.ndarray, torque: float) -> tuple[list[FrameTransform], SceneUpdate]:
  """The arm and pendulum frames, and the scene: both bodies, the torque on the arm and the path of the tip so far.

  `history` holds the angles `(theta, phi)` at every step so far, the last row being now. The
  bodies are drawn in their own frames and the frames do the moving.
  """
  theta, phi = history[-1]
  frames = [
    _frame(time_s, "scene", ARM_FRAME, (0.0, 0.0, shape.height), _yaw_quaternion(phi)),
    # theta turns the pendulum about the arm's own axis, +x.
    _frame(
      time_s,
      ARM_FRAME,
      PENDULUM_FRAME,
      (shape.arm_length, 0.0, 0.0),
      Quaternion(x=float(np.sin(0.5 * theta)), y=0.0, z=0.0, w=float(np.cos(0.5 * theta))),
    ),
  ]
  timestamp = _timestamp(time_s)
  entities = [
    SceneEntity(
      timestamp=timestamp, frame_id=ARM_FRAME, id="furuta/arm", cubes=[_rod(shape.arm_length, "x", _color(FURUTA_COLORS["arm"]), shape.rod_diameter)]
    ),
    SceneEntity(
      timestamp=timestamp,
      frame_id=PENDULUM_FRAME,
      id="furuta/pendulum",
      cubes=[_rod(shape.pendulum_length, "z", _color(FURUTA_COLORS["pendulum"]), shape.rod_diameter)],
      spheres=[_sphere((0.0, 0.0, shape.pendulum_length), 2.0 * shape.tip_radius, _color(FURUTA_COLORS["tip"]))],
    ),
  ]
  # The torque pushes the arm tip sideways, so the arrow rides the arm frame along +y.
  arrows = _vector_arrow(
    (shape.arm_length, 0.0, 0.0), (0.0, torque, 0.0), _color(FURUTA_COLORS["torque"]), scale=shape.torque_scale, shaft_diameter=shape.rod_diameter
  )
  if arrows:
    entities.append(SceneEntity(timestamp=timestamp, frame_id=ARM_FRAME, id="furuta/torque", arrows=arrows))
  if len(history) > 1:
    trail = _strip(np.array([shape.tip(*angles) for angles in history]), 0.4 * shape.rod_diameter, _color(FURUTA_COLORS["trail"], 0.7))
    entities.append(SceneEntity(timestamp=timestamp, frame_id="scene", id="furuta/trail", lines=[trail]))
  return frames, SceneUpdate(entities=entities)


def furuta_plan_scene(time_s: float, shape: FurutaShape, plan: np.ndarray) -> SceneUpdate:
  """The path the plan takes the pendulum tip along, from the angles `(theta, phi)` at every node."""
  points = np.array([shape.tip(theta, phi) for theta, phi in plan])
  rgb = FURUTA_COLORS["plan"]
  entity = SceneEntity(
    timestamp=_timestamp(time_s),
    frame_id="scene",
    id="furuta/plan",
    lines=[_strip(points, 0.5 * shape.rod_diameter, _color(rgb, 0.9))],
    spheres=[_sphere(point, shape.tip_radius, _color(rgb, 0.35)) for point in points],
  )
  return SceneUpdate(entities=[entity])
