import scaly as sc


@sc.struct
class Pose:
  position: sc.Vector3d
  angle: sc.Scalar64


@sc.struct
class State:
  pose: Pose
  velocity: sc.Vector3d
