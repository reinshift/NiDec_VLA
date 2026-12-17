"""USD drive commands for the DAM dispatch fixtures. Opening 1 is open, 0 is closed."""

from math import isfinite

from pxr import UsdPhysics


def set_openings(stage, robot_path, *, left=None, right=None):
    """Set either or both normalized openings on a composed Isaac Sim stage."""
    root = stage.GetPrimAtPath(robot_path)
    if not root:
        raise ValueError(f"No DAM robot at {robot_path}")

    commands = []
    for side, value in (("L", left), ("R", right)):
        if value is None:
            continue
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{side} opening must be between 0 and 1")
        targets = root.GetRelationship(f"fixture:clamp{side}").GetTargets()
        joint = UsdPhysics.PrismaticJoint.Get(stage, targets[0]) if len(targets) == 1 else None
        if not joint:
            raise ValueError(f"No dispatch clamp {side} on {robot_path}")
        drive = UsdPhysics.DriveAPI.Get(joint.GetPrim(), UsdPhysics.Tokens.linear)
        if not drive:
            raise ValueError(f"No linear drive on {joint.GetPath()}")
        low = joint.GetLowerLimitAttr().Get()
        high = joint.GetUpperLimitAttr().Get()
        commands.append((drive, low + (high - low) * (1 - value)))

    for drive, target in commands:
        drive.GetTargetPositionAttr().Set(target)
