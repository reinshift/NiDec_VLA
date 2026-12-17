"""Author the transfer workcell and its ROS occupancy map with OpenUSD."""

import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parent
STAGE = HERE / "workcell.usda"
ROOM_X, ROOM_Y, ROOM_Z = 9.60, 6.60, 3.20
RESOLUTION = 0.05
SOURCE = (-3.15, 2.45)
TARGET = (3.20, -2.45)
RACK_HALF_SIZE = (0.675, 0.525)
RACK_ASSET = "props/dispatch_rack.usd"
CRATE_ASSET = "props/dispatch_crate.usd"
ROBOT_ASSET = "../../robot/DAM_Tron2A/dam_dispatch.usda"
WAYPOINTS = {
    "Start": (-3.15, -0.62, 90),
    "SourceStaging": (-3.15, 0.82, 90),
    "SourceDock": (-3.15, 1.30, 90),
    "AisleWest": (-3.15, 0.10, 0),
    "AisleEast": (3.20, 0.10, -90),
    "TargetStaging": (3.20, -0.82, -90),
    "TargetDock": (3.20, -1.30, -90),
}
FINISHES = {
    "Concrete": ((0.19, 0.21, 0.22), 0.49, 0),
    "FloorJoint": ((0.10, 0.113, 0.122), 0.74, 0),
    "Wall": ((0.59, 0.63, 0.64), 0.76, 0),
    "LowerCladding": ((0.245, 0.32, 0.35), 0.65, 0.05),
    "Roof": ((0.52, 0.55, 0.56), 0.77, 0),
    "Steel": ((0.20, 0.24, 0.27), 0.45, 0.50),
    "DarkSteel": ((0.045, 0.065, 0.078), 0.42, 0.36),
    "Hardware": ((0.34, 0.38, 0.40), 0.32, 0.73),
    "Cabinet": ((0.57, 0.60, 0.59), 0.44, 0.12),
    "MachineBlue": ((0.012, 0.13, 0.29), 0.36, 0.19),
    "LaneBlue": ((0.012, 0.137, 0.32), 0.39, 0),
    "ElectricalGreen": ((0.06, 0.34, 0.11), 0.32, 0),
    "StopRed": ((0.66, 0.036, 0.020), 0.34, 0),
    "SafetyYellow": ((0.83, 0.45, 0.019), 0.4, 0.05),
    "Glass": ((0.043, 0.092, 0.12), 0.15, 0.30),
    "Screen": ((0.035, 0.21, 0.31), 0.28, 0.02),
    "Lamp": ((0.80, 0.84, 0.87), 0.38, 0),
    "Laminate": ((0.32, 0.36, 0.38), 0.56, 0),
    "StationA": ((0.70, 0.73, 0.74), 0.55, 0),
    "StationB": ((0.70, 0.73, 0.74), 0.55, 0),
}
TEXTURES = {"Concrete": "concrete.png", "Laminate": "worktop.png",
            "StationA": "station_a.png", "StationB": "station_b.png"}


def material(stage, name, color, roughness, metallic):
    surface = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, surface.GetPath().AppendChild("Preview"))
    shader.CreateIdAttr("UsdPreviewSurface")
    albedo = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    albedo.Set(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    if name == "Lamp":
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set((0.26, 0.29, 0.33))
    if texture := TEXTURES.get(name):
        reader = UsdShade.Shader.Define(stage, surface.GetPath().AppendChild("ReadUV"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        tex = UsdShade.Shader.Define(stage, surface.GetPath().AppendChild("Albedo"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("textures/" + texture))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        albedo.ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    surface.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return surface


def vertical_blanking(box, prefix, x, front, sign, width, height, style):
    """Put trim, latch, and cooling slots on an electrical cabinet."""
    face = lambda distance: front - sign * distance
    box(f"{prefix}/Door", (x, face(.009), height / 2 + .08),
        (width * .85, .018, height * .76), style)
    grip_x = x + width * .31
    for z in (height * .58, height * .70):
        box(f"{prefix}/LatchFoot{int(z * 1000)}", (grip_x, face(.027), z), (.033, .028, .032), "Hardware")
    box(f"{prefix}/Latch", (grip_x, face(.048), height * .64), (.026, .021, height * .16), "DarkSteel")
    for n in range(5):
        z = .41 + .027 * n
        box(f"{prefix}/Louver{n}", (x - width * .08, face(.021), z), (width * .48, .009, .011), "DarkSteel")


def furnish_workstations(box, cylinder, plane):
    """Detail the service equipment within the clearances used by the map."""
    for name, x, y, w, d, height in (
        ("Mill", -.72, 2.47, 1.90, 1.12, 1.85),
        ("Controls", 1.08, 2.60, .74, .82, 1.47),
        ("Inspection", .42, -2.48, 1.30, .98, 1.52),
    ):
        path = f"Equipment/{name}"
        sign = math.copysign(1.0, y)
        front = y - sign * d / 2
        box(f"{path}/Cabinet", (x, y, (height + .20) / 2),
            (w, d, height - .20), "Cabinet", collision=True, map_obstacle=True)
        box(f"{path}/Base", (x, y, .16), (w + .018, d + .018, .22), "DarkSteel",
            collision=True, map_obstacle=True)
        box(f"{path}/Header", (x, y, height), (w + .04, d + .04, .085), "MachineBlue",
            collision=True, map_obstacle=True)
        for sx in (-1, 1):
            for sy in (-1, 1):
                cylinder(f"{path}/Foot_{sx + 1}{sy + 1}", (x + sx * (w / 2 - .10), y + sy * (d / 2 - .09), .031),
                         .045, .062, "Z", "Hardware")
        if name == "Mill":
            for i, ax in enumerate((x - .45, x + .21)):
                box(f"{path}/SlideDoor{i}", (ax, front - .009, 1.12), (.62, .022, 1.23), "MachineBlue")
                box(f"{path}/WindowFrame{i}", (ax, front - .024, 1.26), (.48, .022, .59), "DarkSteel")
                box(f"{path}/ObservationGlass{i}", (ax, front - .037, 1.26), (.419, .013, .52), "Glass")
                box(f"{path}/DoorPull{i}", (ax + .25, front - .054, 1.08), (.021, .054, .22), "Hardware")
            box(f"{path}/DoorTrack", (x - .11, front - .027, 1.74), (1.46, .039, .035), "Hardware")
        else:
            vertical_blanking(box, path, x, front, sign, w, height, "MachineBlue" if name == "Controls" else "Cabinet")
        ui = x + .68 if name == "Mill" else x - .06
        panel_z = 1.34 if name == "Mill" else 1.23
        box(f"{path}/Console", (ui, front - sign * .050, panel_z), (.28, .09, .31), "DarkSteel")
        box(f"{path}/DisplayBezel", (ui, front - sign * .100, panel_z + .040), (.23, .020, .135), "Hardware")
        box(f"{path}/Display", (ui, front - sign * .112, panel_z + .040), (.205, .012, .109), "Screen")
        for i, finish in enumerate(("ElectricalGreen", "StopRed", "SafetyYellow")):
            cylinder(f"{path}/Button{i}", (ui + .066 * (i - 1), front - sign * .105, panel_z - .085),
                     .017, .026, "Y", finish)
        if name != "Controls":
            light_x = x + w * .32
            cylinder(f"{path}/BeaconStem", (light_x, y + .21, height + .075), .022, .095, "Z", "DarkSteel")
            for i, finish in enumerate(("ElectricalGreen", "SafetyYellow", "StopRed")):
                cylinder(f"{path}/Beacon{i}", (light_x, y + .21, height + .13 + i * .038),
                         .027, .034, "Z", finish)

    # Open service bench and lower tray in the south cell.
    x, y = -1.45, -2.46
    path = "Equipment/Assembly"
    box(f"{path}/Top", (x, y, .913), (1.76, 1.06, .064), "DarkSteel", collision=True, map_obstacle=True)
    plane(f"{path}/LaminateTop", (x, y, .946), (1.75, 1.05), "Laminate", (2.0, 1.0))
    box(f"{path}/LowerShelf", (x, y + .045, .285), (1.62, .92, .044), "Cabinet", collision=True)
    for a in (-1, 1):
        for b in (-1, 1):
            tag = f"{a + 1}{b + 1}"
            bx, by = x + a * .789, y + b * .461
            box(f"{path}/Leg{tag}", (bx, by, .465), (.055, .055, .89), "DarkSteel", collision=True)
            box(f"{path}/Foot{tag}", (bx, by, .022), (.086, .085, .044), "Hardware")
    box(f"{path}/Pegboard", (x, y - .491, 1.22), (1.61, .043, .48), "Steel", collision=True)
    for n in range(11):
        for row in range(3):
            cylinder(f"{path}/Peg{n}_{row}", (x - .67 + .132 * n, y - .468, 1.11 + row * .087),
                     .006, .002, "Y", "DarkSteel")
    for i, dx in enumerate((-.52, -.14, .46)):
        box(f"{path}/Bin{i}", (x + dx, y - .26, 1.02), (.30, .30, .139), "MachineBlue")
        box(f"{path}/Lid{i}", (x + dx, y - .26, 1.094), (.315, .315, .016), "Steel")
    box(f"{path}/Drawer", (x + .50, y + .10, .73), (.61, .62, .23), "Cabinet", collision=True)
    box(f"{path}/DrawerPull", (x + .50, y + .416, .75), (.25, .029, .029), "Hardware")


def build(stage):
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    stage.SetFramesPerSecond(60)
    stage.SetTimeCodesPerSecond(60)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    for path in ("Room", "Equipment", "Markings", "Stations", "Navigation", "Cameras", "Lights", "Looks"):
        UsdGeom.Scope.Define(stage, f"/World/{path}")
    looks = {k: material(stage, k, *v) for k, v in FINISHES.items()}
    occupied = []

    def box(path, center, size, finish, *, collision=False, map_obstacle=False):
        prim = UsdGeom.Cube.Define(stage, "/World/" + path)
        prim.CreateSizeAttr(1)
        prim.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
        prim.AddTranslateOp().Set(Gf.Vec3d(*center))
        prim.AddScaleOp().Set(Gf.Vec3f(*size))
        p = prim.GetPrim()
        UsdShade.MaterialBindingAPI.Apply(p).Bind(looks[finish])
        if collision:
            UsdPhysics.CollisionAPI.Apply(p)
        if map_obstacle:
            x, y, _ = center
            sx, sy, _ = size
            occupied.append((x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2))
        return p

    def cylinder(path, center, radius, length, axis, finish, *, collision=False, map_obstacle=False):
        shape = UsdGeom.Cylinder.Define(stage, "/World/" + path)
        shape.CreateAxisAttr(axis)
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(length)
        half = [radius] * 3
        half["XYZ".index(axis)] = length / 2
        shape.CreateExtentAttr([tuple(-entry for entry in half), tuple(half)])
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        p = shape.GetPrim()
        UsdShade.MaterialBindingAPI.Apply(p).Bind(looks[finish])
        if collision:
            UsdPhysics.CollisionAPI.Apply(p)
        if map_obstacle:
            x, y, _ = center
            occupied.append((x - half[0], y - half[1], x + half[0], y + half[1]))
        return p

    def plane(path, center, size, finish, tiles=(1.0, 1.0), facing=0):
        """Create a UV-mapped floor, worktop, or north/south-facing sign."""
        x, y, z = center
        w, h = (n / 2 for n in size)
        if facing:
            points = [(x - facing * w, y, z - h), (x + facing * w, y, z - h),
                      (x + facing * w, y, z + h), (x - facing * w, y, z + h)]
        else:
            points = [(x - w, y - h, z), (x + w, y - h, z), (x + w, y + h, z), (x - w, y + h, z)]
        face = UsdGeom.Mesh.Define(stage, "/World/" + path)
        face.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        face.CreatePointsAttr(points)
        face.CreateFaceVertexCountsAttr([4])
        face.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        face.CreateDoubleSidedAttr(True)
        face.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(face.GetPointsAttr().Get()))
        u, v = tiles
        UsdGeom.PrimvarsAPI(face).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                              UsdGeom.Tokens.vertex).Set([(0, 0), (u, 0), (u, v), (0, v)])
        UsdShade.MaterialBindingAPI.Apply(face.GetPrim()).Bind(looks[finish])

    def place(path, translation, yaw=0, asset=None):
        xform = UsdGeom.Xform.Define(stage, path)
        prim = xform.GetPrim()
        if asset:
            prim.GetReferences().AddReference(asset)
        orientation = Gf.Rotation(Gf.Vec3d.ZAxis(), yaw).GetQuat()
        # DAM already has a translate/orient/scale stack in the source articulation.
        for op, value in (("translate", Gf.Vec3d(*translation)), ("orient", orientation)):
            attribute = prim.GetAttribute(f"xformOp:{op}")
            if attribute:
                attribute.Set(value)
            elif op == "translate":
                xform.AddTranslateOp().Set(value)
            elif yaw:
                xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(value)
        return prim

    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr((0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    physics.GetPrim().AddAppliedSchema("PhysxSceneAPI")
    for name, kind, value in (("enableGPUDynamics", Sdf.ValueTypeNames.Bool, False),
                              ("broadphaseType", Sdf.ValueTypeNames.Token, "MBP"),
                              ("timeStepsPerSecond", Sdf.ValueTypeNames.UInt, 120)):
        physics.GetPrim().CreateAttribute(f"physxScene:{name}", kind).Set(value)

    floor = box("Room/Floor", (0, 0, -0.08), (ROOM_X + .36, ROOM_Y + .36, .16), "Concrete", collision=True)
    UsdGeom.Imageable(floor).MakeInvisible()
    plane("Room/FloorFinish", (0, 0, 0), (ROOM_X + .34, ROOM_Y + .34), "Concrete", (6, 4))
    for i, x in enumerate((-3.6, -2.4, -1.2, 0, 1.2, 2.4, 3.6)):
        box(f"Room/FloorJointX{i}", (x, 0, .00018), (.009, ROOM_Y, .00024), "FloorJoint")
    for i, y in enumerate((-2.2, -1.1, 1.1, 2.2)):
        box(f"Room/FloorJointY{i}", (0, y, .00019), (ROOM_X, .009, .00024), "FloorJoint")
    grip = UsdShade.Material.Define(stage, "/World/Looks/FloorPhysics")
    friction = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
    friction.CreateStaticFrictionAttr(.85)
    friction.CreateDynamicFrictionAttr(.68)
    friction.CreateRestitutionAttr(.02)
    UsdShade.MaterialBindingAPI.Apply(floor).Bind(grip, materialPurpose="physics")

    for name, x, y, sx, sy in (
        ("North", 0, ROOM_Y / 2 + .09, ROOM_X + .36, .18),
        ("South", 0, -ROOM_Y / 2 - .09, ROOM_X + .36, .18),
        ("East", ROOM_X / 2 + .09, 0, .18, ROOM_Y),
        ("West", -ROOM_X / 2 - .09, 0, .18, ROOM_Y),
    ):
        box(f"Room/{name}Wall", (x, y, ROOM_Z / 2), (sx, sy, ROOM_Z), "Wall", collision=True)
        group = f"Room/{name}Trim"
        UsdGeom.Scope.Define(stage, f"/World/{group}")
        dx = math.copysign(.097, x) if x else 0
        dy = math.copysign(.097, y) if y else 0
        xx, yy = x - dx, y - dy
        along = ROOM_Y if x else ROOM_X
        count = 6 if x else 8
        span = along / count

        def trim_size(width, thickness, height):
            return (thickness, width, height) if x else (width, thickness, height)

        for i in range(count):
            u = (i + .5) * span - along / 2
            box(f"{group}/Panel{i}", (xx if x else u, u if x else yy, .58),
                trim_size(span - .016, .015, .94), "LowerCladding")
            if i > 0:
                seam = i * span - along / 2
                box(f"{group}/Seam{i}", (xx if x else seam, seam if x else yy, 2.10),
                    trim_size(.011, .010, 1.97), "Steel")
        # Kick plate, rail between panel finishes, and electrical trunk.
        box(f"{group}/Skirting", (xx, yy, .070), trim_size(along, .029, .14), "DarkSteel")
        box(f"{group}/PanelRail", (xx, yy, 1.065), trim_size(along, .035, .044), "Hardware")
        box(f"{group}/ServiceTrunk", (xx, yy, 2.79), trim_size(along, .060, .064), "Steel")
    box("Room/Ceiling", (0, 0, ROOM_Z + .06), (ROOM_X + .36, ROOM_Y + .36, .12), "Roof", collision=True)
    for i, x in enumerate((-3.6, -1.2, 1.2, 3.6), 1):
        box(f"Room/CeilingBeam{i}", (x, 0, 3.115), (.17, ROOM_Y, .17), "Steel")
        for side, y in (("North", 1.46), ("South", -1.46)):
            box(f"Room/{side}LampHousing{i}", (x, y, 3.049), (1.64, .184, .057), "Hardware")
            box(f"Room/{side}LampLens{i}", (x, y, 3.015), (1.53, .148, .015), "Lamp")

    # Closed utility door inside the west wall. The frame and panel are fitted to the wall.
    box("Room/WestTrim/DoorFrame", (-4.769, .07, 1.115), (.063, 1.06, 2.23), "DarkSteel")
    box("Room/WestTrim/DoorLeaf", (-4.729, .07, 1.082), (.031, .929, 2.14), "Cabinet",
        collision=True, map_obstacle=True)
    box("Room/WestTrim/DoorKick", (-4.709, .07, .161), (.009, .88, .272), "Hardware")
    box("Room/WestTrim/DoorWindowFrame", (-4.705, .07, 1.511), (.022, .42, .49), "DarkSteel")
    box("Room/WestTrim/DoorWindow", (-4.689, .07, 1.511), (.014, .366, .431), "Glass")
    box("Room/WestTrim/DoorHandle", (-4.667, -.26, 1.01), (.062, .12, .026), "Hardware")

    furnish_workstations(box, cylinder, plane)

    for name, x0, x1, y in (("NorthGuard", -1.85, 1.65, 1.43),
                            ("SouthGuard", -2.48, 1.22, -1.44)):
        path = f"Equipment/{name}"
        UsdGeom.Scope.Define(stage, "/World/" + path)
        for i, x in enumerate((x0, (x0 + x1) / 2, x1), 1):
            cylinder(f"{path}/Post{i}", (x, y, .46), .040, .92, "Z", "SafetyYellow",
                     collision=True, map_obstacle=True)
            box(f"{path}/Foot{i}", (x, y, .015), (.13, .13, .03), "Steel",
                collision=True, map_obstacle=True)
            cylinder(f"{path}/PostCap{i}", (x, y, .916), .043, .016, "Z", "DarkSteel")
            for bx in (-1, 1):
                for by in (-1, 1):
                    cylinder(f"{path}/Bolt{i}_{bx + 1}{by + 1}", (x + .048 * bx, y + .048 * by, .031),
                             .008, .012, "Z", "Hardware")
        for i, z in enumerate((.49, .82), 1):
            cylinder(f"{path}/Rail{i}", ((x0 + x1) / 2, y, z), .031, x1 - x0, "X",
                     "SafetyYellow", collision=True, map_obstacle=True)

    box("Markings/BlueStripe", (0, -.66, .00045), (8.75, .47, .0007), "LaneBlue")
    for i, y in enumerate((-.92, -.40), 1):
        box(f"Markings/YellowEdge{i}", (0, y, .0009), (8.75, .035, .00065), "SafetyYellow")
    for name, (x, y) in (("A", SOURCE), ("B", TARGET)):
        side = 1 if y > 0 else -1
        sign_y = side * (ROOM_Y / 2 - .032)
        box(f"Room/{'North' if side > 0 else 'South'}Trim/Station{name}Plate",
            (x, sign_y, 1.95), (.92, .023, .33), "Hardware")
        plane(f"Room/{'North' if side > 0 else 'South'}Trim/Station{name}Sign",
              (x, sign_y - side * .012, 1.95), (.89, .30), f"Station{name}", facing=side)
        for sx in (-1, 1):
            for sy in (-1, 1):
                qx, qy = x + sx * .77, y + sy * .65
                tag = f"Markings/{name}_{1 if sx > 0 else 0}{1 if sy > 0 else 0}"
                box(f"{tag}_X", (qx - sx * .10, qy, .001), (.24, .036, .001), "SafetyYellow")
                box(f"{tag}_Y", (qx, qy - sy * .10, .001), (.036, .24, .001), "SafetyYellow")

    source = place("/World/Stations/Source", (*SOURCE, 0))
    target = place("/World/Stations/Target", (*TARGET, 0), 180)
    for station, (x, y) in ((source, SOURCE), (target, TARGET)):
        stage.DefinePrim(station.GetPath().AppendChild("Rack"), "Xform").GetReferences().AddReference(RACK_ASSET)
        hx, hy = RACK_HALF_SIZE
        occupied.append((x - hx, y - hy, x + hx, y + hy))
    for name, x in (("Left", -.415), ("Center", 0), ("Right", .415)):
        place(f"/World/Stations/Source/Reserve{name}", (x, -.35, .6802), asset=CRATE_ASSET)
    payload = place("/World/Stations/Source/TransferCrate", (0, -.35, .4302), asset=CRATE_ASSET)
    drop = place("/World/Stations/Target/DropSlot", (0, -.35, .4302))

    for name, (x, y, heading) in WAYPOINTS.items():
        place(f"/World/Navigation/{name}", (x, y, 0), heading)
    for name, keys in (
        ("approachRoute", ("Start", "SourceStaging", "SourceDock")),
        ("transferRoute", ("SourceDock", "SourceStaging", "AisleWest", "AisleEast", "TargetStaging", "TargetDock")),
    ):
        stage.GetPrimAtPath("/World/Navigation").CreateRelationship(
            f"navigation:{name}", custom=True).SetTargets([f"/World/Navigation/{key}" for key in keys])

    x, y, heading = WAYPOINTS["Start"]
    robot = place("/World/DAM", (x, y, 1.268), heading, ROBOT_ASSET)
    joints = robot.GetChild("joints")
    lift = UsdPhysics.DriveAPI(joints.GetChild("lift_Joint"), UsdPhysics.Tokens.linear)
    lift.CreateTargetPositionAttr(0)
    lift.CreateStiffnessAttr(1_000_000)
    lift.CreateDampingAttr(20_000)
    for j in joints.GetChildren():
        if j.GetName().startswith("wheel_"):
            drive = UsdPhysics.DriveAPI(j, UsdPhysics.Tokens.angular)
            drive.CreateStiffnessAttr(0)
            # USD angular drives use degrees; the standalone damping is N*m per rad/s.
            drive.CreateDampingAttr(4.5 * math.pi / 180)
            drive.CreateTargetVelocityAttr(0)

    for name, prim in (("robot", robot), ("payload", payload), ("sourceRack", source.GetChild("Rack")),
                       ("targetRack", target.GetChild("Rack")), ("dropSlot", drop)):
        world.CreateRelationship("task:" + name, custom=True).SetTargets([prim.GetPath()])

    def look_at(prim, eye, at):
        frame = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*at), Gf.Vec3d.ZAxis()).GetInverse()
        UsdGeom.Xformable(prim).AddTransformOp().Set(frame)

    ambient = UsdLux.DomeLight.Define(stage, "/World/Lights/Ambient")
    ambient.CreateIntensityAttr(420)
    for i, x in enumerate((-3.55, 0, 3.55), 1):
        light = UsdLux.RectLight.Define(stage, f"/World/Lights/Overhead{i}")
        light.CreateIntensityAttr(4300)
        light.CreateExposureAttr(.6)
        light.CreateWidthAttr(2.1)
        light.CreateHeightAttr(1.25)
        light.AddTranslateOp().Set((x, .05, 3.04))
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)

    def view(name, eye, aim, lens):
        camera = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}")
        camera.CreateFocalLengthAttr(lens)
        camera.CreateHorizontalApertureAttr(.36)
        camera.CreateVerticalApertureAttr(.24)
        camera.CreateClippingRangeAttr((.02, 60))
        look_at(camera.GetPrim(), eye, aim)
        return camera.GetPath()

    eye, aim = (4.42, 1.06, 2.68), (-1.70, .14, .77)
    camera = view("AisleOverview", eye, aim, .185)
    view("SourceView", (-1.51, -.42, 1.90), (-2.65, 1.75, 1.04), .230)
    view("TargetView", (1.70, .38, 1.85), (2.74, -1.98, 1.03), .235)
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {
            "boundCamera": str(camera),
            "Perspective": {"position": Gf.Vec3d(*eye), "target": Gf.Vec3d(*aim)},
        },
        "renderSettings": {
            "rtx:rendermode": "RaytracedLighting",
            "rtx:post:motionblur:enabled": False,
            "rtx:post:histogram:enabled": False,
            "rtx:post:tonemap:op": 6,
            "rtx:post:tonemap:filmIso": 100.0,
            "rtx:post:tonemap:cm2Factor": 1.0,
        },
    }
    stage.GetRootLayer().documentation = "Enclosed dispatch transfer workcell. World/map use metres and Z-up."
    return occupied


def write_map(obstacles):
    """Rasterize the fixed obstacle footprints using ROS map coordinates."""
    width, height = round(ROOM_X / RESOLUTION), round(ROOM_Y / RESOLUTION)
    origin_x, origin_y = -ROOM_X / 2, -ROOM_Y / 2
    pixels = bytearray()
    for row in range(height - 1, -1, -1):
        y = origin_y + row * RESOLUTION
        for col in range(width):
            x = origin_x + col * RESOLUTION
            edge = row in (0, height - 1) or col in (0, width - 1)
            blocked = any(x < x1 and x + RESOLUTION > x0 and y < y1 and y + RESOLUTION > y0
                          for x0, y0, x1, y1 in obstacles)
            pixels.append(0 if edge or blocked else 254)
    (HERE / "map.pgm").write_bytes(f"P5\n{width} {height}\n255\n".encode() + pixels)
    (HERE / "map.yaml").write_text(
        f"""image: map.pgm
mode: trinary
resolution: {RESOLUTION}
origin: [{origin_x}, {origin_y}, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.25
""", encoding="utf-8")


def main():
    stage = Usd.Stage.Open(str(STAGE)) if STAGE.exists() else Usd.Stage.CreateNew(str(STAGE))
    stage.GetRootLayer().Clear()
    obstacles = build(stage)
    stage.GetRootLayer().Save()
    write_map(obstacles)


if __name__ == "__main__":
    main()
