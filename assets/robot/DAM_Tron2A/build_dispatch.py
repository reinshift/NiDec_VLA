"""Build the DAM dispatch-crate fixture from the local STEP and copied DAM USD."""

from array import array
from collections import defaultdict
import mmap
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

PACKAGE = Path(__file__).resolve().parent
STEP = PACKAGE.parents[1] / "尼得科.stp"
GEOMETRY = PACKAGE / "dispatch_fixture_geometry.usdc"
ROBOT = PACKAGE / "dam_dispatch.usda"
ROOT = "/DAM_Tron2A"
STROKE = 0.0135
D405_ASSEMBLY = "./attachments/wrist_d405.usdc"
D405_HOUSING_TO_OPTICAL = Gf.Matrix4d().SetRotate(
    Gf.Rotation(Gf.Vec3d.YAxis(), 180)
).SetTranslateOnly(Gf.Vec3d(0.009, 0.0, 0.0192))

# Native NX solid IDs. These tables describe the revision of 尼得科.stp in this project.
TOOLING = {
    "L": {
        "MainPlate": (450178,), "FrontBracket": (450168, 450184),
        "FixedFingers": (*range(450169, 450178), 450179),
        "ActuatorHousing": (142, 450181, 450185, 450186, 450187),
        "Fittings": (450188, 450189), "SensorBracket": (450180,),
        "Carriage": (143,), "MovingJaw": (450182, 450183),
    },
    "R": {
        "MainPlate": (450150,), "FrontBracket": (450140, 450156),
        "FixedFingers": (*range(450141, 450150), 450151),
        "ActuatorHousing": (140, 450153, 450158, 450159, *range(450160, 450165)),
        "Fittings": (450165, 450166, 450167), "SensorBracket": (450152,),
        "Carriage": (141,), "MovingJaw": (450154, 450155),
    },
}
MOVING = {"Carriage", "MovingJaw"}
PALETTE = {
    "MainPlate": ((0.28, 0.32, 0.36), 0.65),
    "FrontBracket": ((0.48, 0.52, 0.55), 0.61),
    "FixedFingers": ((0.26, 0.29, 0.32), 0.58),
    "ActuatorHousing": ((0.07, 0.082, 0.091), 0.33),
    "Fittings": ((0.42, 0.29, 0.11), 0.65),
    "SensorBracket": ((0.12, 0.15, 0.17), 0.55),
    "Carriage": ((0.25, 0.28, 0.31), 0.62),
    "MovingJaw": ((0.48, 0.51, 0.53), 0.62),
    "WristAdapter": ((0.075, 0.11, 0.15), 0.58),
}


def select_step_parts(source, destination, ids):
    """Keep the original B-reps and their dependencies, omitting the rest of the NX export."""
    records = re.compile(rb"(?m)^#(\d+)=")
    refs = re.compile(rb"#(\d+)")
    with source.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        offsets = array("I", [0])
        for match in records.finditer(data):
            number = int(match[1])
            if number >= len(offsets):
                offsets.extend([0] * (number + 1 - len(offsets)))
            offsets[number] = match.start()

        def record(number):
            start = offsets[number]
            end = data.find(b";\r\n", start)
            if not start or end == -1:
                raise ValueError(f"Invalid STEP entity #{number}")
            return data[start:end + 1]

        header = data[:data.find(b"DATA;") + 5]
        representation = record(21)
        assert b"ADVANCED_BREP_SHAPE_REPRESENTATION" in representation
        entities = b",".join(f"#{number}".encode() for number in ids)
        context = refs.findall(representation)[-1]
        selected_representation = (
            representation[:representation.index(b",(") + 2] + entities + b"),#" + context + b");"
        )
        pending = [19, 21, 74, 79, 84]
        selected = {}
        while pending:
            number = pending.pop()
            if number in selected:
                continue
            value = selected_representation if number == 21 else record(number)
            selected[number] = value
            pending.extend(int(ref) for ref in refs.findall(value))
        destination.write_bytes(
            header + b"\n" + b"\n".join(selected[n] for n in sorted(selected)) + b"\nENDSEC;\nEND-ISO-10303-21;\n"
        )


def read_step_meshes(path, ids):
    """Transfer the selected assembly in STEP representation order using OCCT."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Iterator

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or reader.TransferRoots() != 1:
        raise ValueError(f"Could not transfer the selected STEP representation from {path}")
    parts = {}
    solids = TopoDS_Iterator(reader.OneShape())
    for number in ids:
        if not solids.More():
            raise ValueError("The STEP geometry has fewer solids than the fixture part table")
        shape = solids.Value()
        solids.Next()
        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, properties)
        center = properties.CentreOfMass()

        BRepMesh_IncrementalMesh(shape, 0.24, False, 0.26, False)
        points, triangles = [], []
        faces = TopExp_Explorer(shape, TopAbs_FACE)
        while faces.More():
            face = TopoDS.Face(faces.Current())
            location = TopLoc_Location()
            triangulation = BRep_Tool.Triangulation_s(face, location)
            if triangulation:
                offset = len(points) - 1
                transform = location.Transformation()
                for index in range(1, triangulation.NbNodes() + 1):
                    p = triangulation.Node(index).Transformed(transform)
                    points.append((p.X(), p.Y(), p.Z()))
                for index in range(1, triangulation.NbTriangles() + 1):
                    vertices = triangulation.Triangle(index).Get()
                    if face.Orientation() == TopAbs_REVERSED:
                        vertices = vertices[::-1]
                    triangles.append(tuple(offset + index for index in vertices))
            faces.Next()
        if not triangles or properties.Mass() <= 0:
            raise ValueError(f"STEP solid #{number} produced no positive-volume mesh")
        parts[number] = (np.array(points), np.array(triangles),
                         np.array((center.X(), center.Y(), center.Z())), properties.Mass())
    if solids.More():
        raise ValueError("The STEP geometry has more solids than the fixture part table")
    return parts


def usd_mesh(stage, path, points, triangles):
    mesh = UsdGeom.Mesh.Define(stage, path)
    packed = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32))
    mesh.CreatePointsAttr(packed)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(packed))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(triangles, dtype=np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def merge(parts):
    points, triangles = [], []
    count = 0
    for vertices, faces, _, _ in parts:
        points.append(vertices)
        triangles.append(faces + count)
        count += len(vertices)
    return np.concatenate(points), np.concatenate(triangles)


def appearance(prim, name, container):
    stage = prim.GetStage()
    color, metallic = PALETTE[name]
    material = UsdShade.Material.Define(stage, f"{container}/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    for field, kind, value in (
        ("diffuseColor", Sdf.ValueTypeNames.Color3f, color),
        ("metallic", Sdf.ValueTypeNames.Float, metallic),
        ("roughness", Sdf.ValueTypeNames.Float, 0.42),
    ):
        shader.CreateInput(field, kind).Set(value)
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def mesh_collider(stage, path, points):
    hull = ConvexHull(np.unique(points.round(7), axis=0))
    vertices = hull.points[hull.vertices]
    indices = {old: new for new, old in enumerate(hull.vertices)}
    triangles = []
    for corners, equation in zip(hull.simplices, hull.equations, strict=True):
        a, b, c = hull.points[corners]
        if np.dot(np.cross(b - a, c - a), equation[:3]) < 0:
            corners = corners[::-1]
        triangles.append([indices[index] for index in corners])
    collider = usd_mesh(stage, path, vertices, triangles).GetPrim()
    UsdPhysics.CollisionAPI.Apply(collider)
    UsdPhysics.MeshCollisionAPI.Apply(collider).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    return collider


def cube(stage, path, low, high):
    size = np.subtract(high, low)
    center = np.add(high, low) / 2
    result = UsdGeom.Cube.Define(stage, path)
    result.CreateSizeAttr(1)
    result.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
    result.AddTranslateOp().Set(Gf.Vec3d(*center))
    result.AddScaleOp().Set(Gf.Vec3f(*size))
    return result.GetPrim()


def colliders(stage, path, groups, moving):
    scope = UsdGeom.Scope.Define(stage, path)
    UsdGeom.Imageable(scope).CreatePurposeAttr(UsdGeom.Tokens.guide)
    if moving:
        selected = {"JawPlate": [groups["MovingJaw"][0][0]]}
        contact_names = {"JawPlate"}
    else:
        fingers = groups["FixedFingers"]
        selected = {
            "MainPlate": [part[0] for part in groups["MainPlate"]],
            "FrontBracket": [part[0] for part in groups["FrontBracket"]],
            "Actuator": [groups["ActuatorHousing"][0][0]],
            "Finger": [np.concatenate([p[0] for p in fingers[i:i + 3]]) for i in (0, 3, 6)],
        }
        contact_names = {"Finger"}
    for name, shapes in selected.items():
        for index, points in enumerate(shapes, 1):
            prim = mesh_collider(stage, f"{path}/{name}_{index}", points)
            if name in contact_names:
                material_path = scope.GetPath().GetParentPath().AppendChild("PadMaterial")
                material = UsdShade.Material.Define(stage, material_path)
                physical = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
                physical.CreateStaticFrictionAttr(0.85)
                physical.CreateDynamicFrictionAttr(0.70)
                physical.CreateRestitutionAttr(0.03)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
            # Millimetric CAD margins need a smaller contact shell than the default.
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, False).Set(0.0012)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float, False).Set(0.0)


def attach_adapter(stage, group, side):
    path = f"{group}/WristAdapter"
    adapter = UsdGeom.Xform.Define(stage, path)
    # The published DAM wrist ends at the fixed grasper joint at nominal diameter 60 mm.
    flange = UsdGeom.Cylinder.Define(stage, f"{path}/Flange")
    flange.CreateRadiusAttr(0.029)
    flange.CreateHeightAttr(0.0085)
    flange.CreateExtentAttr([(-0.029, -0.029, -0.00425), (0.029, 0.029, 0.00425)])
    flange.AddTranslateOp().Set((0, 0, -0.00425))
    UsdPhysics.CollisionAPI.Apply(flange.GetPrim())

    sign = 1 if side == "L" else -1
    for name, x0, x1, y0, y1, z0, z1 in (
        ("OffsetBlock", -0.028, 0.012, -0.010, 0.014, -0.026, -0.008),
        ("PlateShoe", -0.033, 0.001, 0.0035, 0.0135, -0.055, -0.018),
    ):
        lo, hi = sorted((sign * y0, sign * y1))
        prim = cube(stage, f"{path}/{name}", (x0, lo, z0), (x1, hi, z1))
        UsdPhysics.CollisionAPI.Apply(prim)
    appearance(adapter.GetPrim(), "WristAdapter", group)


def write_geometry(path, raw_parts):
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/DispatchFixtures").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    mass_properties = {}
    for side, mapping in TOOLING.items():
        # CAD (X,Y,Z) becomes tool (Y,Z,X). The fixed DAM flange is the origin.
        datum = np.array((-67.0, 198.8655 if side == "L" else -198.7748, -558.8969))
        groups = defaultdict(list)
        for name, ids in mapping.items():
            for number in ids:
                points, faces, center, volume = raw_parts[number]
                points = (points[:, [2, 0, 1]] - datum) * 0.001
                center = (center[[2, 0, 1]] - datum) * 0.001
                groups[name].append((points, faces, center, volume))

        for link_name, moving in (("Fixed", False), ("Slide", True)):
            group = f"/DispatchFixtures/{side}/{link_name}"
            UsdGeom.Xform.Define(stage, group)
            content = {name: parts for name, parts in groups.items() if (name in MOVING) == moving}
            mass_parts = []
            for name, parts in content.items():
                mesh = usd_mesh(stage, f"{group}/{name}", *merge(parts))
                mesh.GetPrim().CreateAttribute("fixture:sourceStepEntities", Sdf.ValueTypeNames.IntArray,
                                               custom=True).Set(list(mapping[name]))
                appearance(mesh.GetPrim(), name, group)
                if name == "SensorBracket":
                    # Keep this CAD solid in the geometry library for inspection. The mounted
                    # robot uses a different camera seat, so omit the interfering bracket's mass.
                    continue
                density = 7.85e-6 if name == "Fittings" else 2.70e-6
                for points, _, center, volume in parts:
                    mass_parts.append((volume * density, center, np.ptp(points, axis=0)))
            colliders(stage, f"{group}/Colliders", content, moving)
            if not moving:
                attach_adapter(stage, group, side)
                mass_parts.append((0.124, np.array((0.0, 0.0, -0.015)), np.array((0.058, 0.058, 0.055))))
                mass_parts.append((0.100, np.array((0.074, 0.0, -0.122)), np.array((0.115, 0.046, 0.050))))
            mass = sum(m for m, _, _ in mass_parts)
            center = sum(m * pos for m, pos, _ in mass_parts) / mass
            inertia = np.zeros(3)
            for m, pos, size in mass_parts:
                delta = (pos - center) ** 2
                inertia += m * ((sum(size ** 2) - size ** 2) / 12 + sum(delta) - delta)
            mass_properties[side, link_name] = (mass, center, inertia)
    stage.GetRootLayer().Save()
    return mass_properties


def set_mass(prim, properties):
    mass, center, moments = properties
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    api.CreatePrincipalAxesAttr(Gf.Quatf(1))


def author_wrist_camera(stage, base, side):
    sign = 1 if side == "L" else -1
    name = "LeftWristCamera" if side == "L" else "RightWristCamera"
    eye = Gf.Vec3d(0.073, -sign * 0.016, -0.136)
    target = Gf.Vec3d(-0.020, -sign * 0.029, -0.162)
    mount = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d.ZAxis()).GetInverse()
    camera = UsdGeom.Camera.Define(stage, base.GetPath().AppendChild(name))
    camera.AddTransformOp().Set(mount)
    # Keep the cropped 640x480 D405 field of view from the DAM calibration.
    camera.CreateHorizontalApertureAttr(0.20955)
    camera.CreateVerticalApertureAttr(0.1571625)
    camera.CreateFocalLengthAttr(0.142321 if side == "L" else 0.142559)
    camera.CreateClippingRangeAttr((0.012, 10))
    camera.CreateFocusDistanceAttr((target - eye).GetLength())
    camera.GetPrim().SetCustomDataByKey("resolution", Gf.Vec2i(640, 480))
    camera.GetPrim().SetCustomDataByKey("mount", "Dispatch fixture with D405 housing. Optical pose is a simulation estimate.")

    path = base.GetPath().AppendChild(f"{name}Mount")
    group = UsdGeom.Xform.Define(stage, path)
    assembly = UsdGeom.Xform.Define(stage, path.AppendChild("D405"))
    assembly.GetPrim().GetReferences().AddReference(D405_ASSEMBLY)
    assembly.AddTransformOp().Set(mount)
    housing = assembly.GetPrim().GetChild("CameraHousing")
    legacy_bracket = assembly.GetPrim().GetChild("WristBracket")
    if not housing.IsA(UsdGeom.Mesh) or not legacy_bracket:
        raise ValueError(f"{D405_ASSEMBLY} is missing the expected D405 housing or legacy bracket")
    legacy_bracket.SetActive(False)
    housing_frame = UsdGeom.Xformable(housing)
    housing_frame.ClearXformOpOrder()
    housing_frame.AddTransformOp(opSuffix="opticalAlignment").Set(D405_HOUSING_TO_OPTICAL)

    guides = UsdGeom.Scope.Define(stage, assembly.GetPath().AppendChild("Colliders"))
    UsdGeom.Imageable(guides).CreatePurposeAttr(UsdGeom.Tokens.guide)
    body = cube(stage, guides.GetPath().AppendChild("Housing"),
                (-0.012, -0.021, -0.0038), (0.030, 0.021, 0.0192))
    backplate = cube(stage, assembly.GetPath().AppendChild("Backplate"),
                     (-0.012, -0.021, 0.0194), (0.030, 0.021, 0.0234))
    spacer = cube(stage, assembly.GetPath().AppendChild("BackSpacer"),
                  (0.000, 0.004, 0.0232), (0.018, 0.018, 0.0313))

    rear = mount.Transform(Gf.Vec3d(0.009, 0.011, 0.029))
    x, y, z = rear
    support = cube(stage, path.AppendChild("Support"),
                   (-0.010, y - 0.010, -0.111), (x + 0.006, y + 0.010, -0.102))
    drop = cube(stage, path.AppendChild("Drop"),
                (x - 0.003, y - 0.010, z - 0.005), (x + 0.006, y + 0.010, -0.105))
    for part in (body, backplate, spacer, support, drop):
        UsdPhysics.CollisionAPI.Apply(part)
    appearance(group.GetPrim(), "WristAdapter", path)
    return camera.GetPath()


def write_robot(path, geometry_name, mass_properties):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    root.GetReferences().AddReference("./usd/dam_colored.usda")
    stage.SetDefaultPrim(root)
    Usd.ModelAPI(root).SetKind(Kind.Tokens.component)
    stage.GetRootLayer().documentation = "DAM Tron2A with two driven dispatch-crate fixtures from 尼得科.stp."
    for side in TOOLING:
        mount = UsdPhysics.FixedJoint.Get(stage, f"{ROOT}/joints/grasper_{side}_Joint")
        if not mount:
            raise ValueError(f"The copied DAM has no {side} grasper mount")
        base = stage.GetPrimAtPath(mount.GetBody1Rel().GetTargets()[0])
        for name in ("visuals", "collisions"):
            if child := base.GetChild(name):
                child.SetActive(False)
        fixed_part = UsdGeom.Xform.Define(stage, f"{base.GetPath()}/DispatchFixture").GetPrim()
        fixed_part.GetReferences().AddReference(geometry_name, f"/DispatchFixtures/{side}/Fixed")
        fixed_part.GetChild("SensorBracket").SetActive(False)
        set_mass(base, mass_properties[side, "Fixed"])
        camera_path = author_wrist_camera(stage, base, side)
        root.CreateRelationship(f"fixture:wristCamera{side}", custom=True).SetTargets([camera_path])

        moving = UsdGeom.Xform.Define(stage, f"{ROOT}/dispatch_slide_{side}_Link")
        transform, _ = UsdGeom.XformCache().ComputeRelativeTransform(base, root)
        moving.MakeMatrixXform().Set(transform)
        slide_part = UsdGeom.Xform.Define(stage, f"{moving.GetPath()}/CarriageAssembly").GetPrim()
        slide_part.GetReferences().AddReference(geometry_name, f"/DispatchFixtures/{side}/Slide")
        UsdPhysics.RigidBodyAPI.Apply(moving.GetPrim())
        set_mass(moving.GetPrim(), mass_properties[side, "Slide"])

        joint = UsdPhysics.PrismaticJoint.Define(stage, f"{ROOT}/joints/dispatch_clamp_{side}_Joint")
        joint.CreateBody0Rel().SetTargets([base.GetPath()])
        joint.CreateBody1Rel().SetTargets([moving.GetPath()])
        joint.CreateAxisAttr(UsdPhysics.Tokens.z)
        for attr in (joint.CreateLocalRot0Attr(), joint.CreateLocalRot1Attr()):
            attr.Set(Gf.Quatf(0, Gf.Vec3f(1, 0, 0)))
        joint.CreateLowerLimitAttr(0.0)
        joint.CreateUpperLimitAttr(STROKE)
        joint.CreateCollisionEnabledAttr(False)
        prim = joint.GetPrim()
        prim.AddAppliedSchema("PhysxJointAPI")
        prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, False).Set(0.06)
        prim.AddAppliedSchema("PhysicsJointStateAPI:linear")
        for field in ("position", "velocity"):
            prim.CreateAttribute(f"state:linear:physics:{field}", Sdf.ValueTypeNames.Float, False).Set(0.0)
        drive = UsdPhysics.DriveAPI.Apply(prim, UsdPhysics.Tokens.linear)
        drive.CreateTypeAttr(UsdPhysics.Tokens.force)
        drive.CreateStiffnessAttr(14000)
        drive.CreateDampingAttr(75)
        drive.CreateMaxForceAttr(90)
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateTargetVelocityAttr(0.0)
        root.CreateRelationship(f"fixture:clamp{side}", custom=True).SetTargets([joint.GetPath()])
        UsdPhysics.FilteredPairsAPI.Apply(base).CreateFilteredPairsRel().AddTarget(moving.GetPath())
    stage.GetRootLayer().Save()


def main():
    ids = sorted({part for mapping in TOOLING.values() for solids in mapping.values() for part in solids})
    with TemporaryDirectory() as scratch:
        subset = Path(scratch) / "dispatch_fixture.step"
        select_step_parts(STEP, subset, ids)
        meshes = read_step_meshes(subset, ids)
    # Write in a temporary folder so a geometry or USD authoring failure leaves prior outputs intact.
    with TemporaryDirectory(dir=PACKAGE) as scratch:
        stage_dir = Path(scratch)
        assets = stage_dir / "usd"
        assets.symlink_to(PACKAGE / "usd", target_is_directory=True)
        (stage_dir / "attachments").symlink_to(PACKAGE / "attachments", target_is_directory=True)
        mass = write_geometry(stage_dir / GEOMETRY.name, meshes)
        write_robot(stage_dir / ROBOT.name, GEOMETRY.name, mass)
        (stage_dir / GEOMETRY.name).replace(GEOMETRY)
        (stage_dir / ROBOT.name).replace(ROBOT)


if __name__ == "__main__":
    main()
