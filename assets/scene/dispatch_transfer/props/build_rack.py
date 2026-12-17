"""Build a four-tier dispatch rack in Blender and export a standalone physics USD.

blender --background --python-exit-code 1 --python build_rack.py
"""

import argparse
from math import cos, pi, sin
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

# Meters. X is along the loading face, -Y faces the robot, and Z is up.
LENGTH = 1.35
WIDTH = 1.05
HEIGHT = 1.15
SHELF_PITCH = 0.25
SHELF_HEIGHTS = tuple(0.18 + i * SHELF_PITCH for i in range(4))
POST_SIZE = 0.046
BEAM_HEIGHT = 0.043
GUARD_HEIGHT = 0.032
WHEEL_RADIUS = 0.043

HALF_X = LENGTH / 2
HALF_Y = WIDTH / 2
INNER_X = HALF_X - POST_SIZE
INNER_Y = HALF_Y - POST_SIZE
CASTER_PLATE_BOTTOM = 0.099
ROOT_NAME = "DispatchRack"


def shader(name, color, roughness, metallic=0):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1)
    if material.node_tree is None:
        material.use_nodes = True
    node = material.node_tree.nodes.get("Principled BSDF")
    node.inputs["Base Color"].default_value = (*color, 1)
    node.inputs["Roughness"].default_value = roughness
    node.inputs["Metallic"].default_value = metallic
    return material


def empty(name, parent=None):
    obj = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    obj.empty_display_size = 0.04
    return obj


def mesh_object(name, parent, material, solids, bevel, smooth=False):
    points, faces = [], []
    for vertices, polygons in solids:
        faces.extend(tuple(len(points) + index for index in polygon) for polygon in polygons)
        points.extend(vertices)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    mesh.materials.append(material)
    if smooth:
        for face in mesh.polygons:
            face.use_smooth = True
    if bevel:
        edges = obj.modifiers.new("Rounded edges", "BEVEL")
        edges.width = bevel
        edges.segments = 3
        edges.limit_method = "ANGLE"
        edges.harden_normals = True
    if smooth:
        normals = obj.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
        normals.keep_sharp = True
    return obj


def cuboid(bounds):
    x0, x1, y0, y1, z0, z1 = bounds
    vertices = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    return vertices, [(3, 2, 1, 0), (4, 5, 6, 7),
                      (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def boxes(name, parent, material, bounds, bevel=0.0015):
    return mesh_object(name, parent, material, [cuboid(part) for part in bounds], bevel)


def turned_part(center, axis, profile, sectors=48):
    """Create a capped solid from (axis position, radius) sections."""
    cx, cy, cz = center
    vertices = []
    for offset, radius in profile:
        for i in range(sectors):
            angle = i * 2 * pi / sectors
            u, v = radius * cos(angle), radius * sin(angle)
            local = (offset, u, v) if axis == "X" else (u, v, offset)
            vertices.append((cx + local[0], cy + local[1], cz + local[2]))
    faces = [tuple(reversed(range(sectors)))]
    for band in range(len(profile) - 1):
        for i in range(sectors):
            low = band * sectors
            nxt = (i + 1) % sectors
            faces.append((low + i, low + nxt, low + nxt + sectors, low + i + sectors))
    faces.append(tuple(range(len(vertices) - sectors, len(vertices))))
    return vertices, faces


def perimeter(z0, z1, tube_width, half_x, half_y):
    return [
        (-INNER_X, INNER_X, -half_y, -half_y + tube_width, z0, z1),
        (-INNER_X, INNER_X, half_y - tube_width, half_y, z0, z1),
        (-half_x, -half_x + tube_width, -INNER_Y, INNER_Y, z0, z1),
        (half_x - tube_width, half_x, -INNER_Y, INNER_Y, z0, z1),
    ]


def build_shelf(index, z, parent, frame_material, sheet_material):
    shelf = empty(f"Shelf{index:02}", parent)
    frame = perimeter(z - BEAM_HEIGHT, z - 0.003, POST_SIZE, HALF_X, HALF_Y)
    # Two cross members carry the flat tray, leaving the loading edge flush.
    for x in (-0.32, 0.32):
        frame.append((x - 0.014, x + 0.014, -INNER_Y, INNER_Y, z - 0.031, z - 0.006))
    boxes("SupportFrame", shelf, frame_material, frame)

    # Extend the sheet into the beam above the trays. The corner posts occupy the cutouts.
    sheet = [
        (-INNER_X, INNER_X, -HALF_Y + 0.003, HALF_Y - 0.003, z - 0.007, z),
        (-HALF_X + 0.003, -INNER_X, -INNER_Y, INNER_Y, z - 0.007, z),
        (INNER_X, HALF_X - 0.003, -INNER_Y, INNER_Y, z - 0.007, z),
    ]
    stops = [
        (-INNER_X, INNER_X, HALF_Y - 0.020, HALF_Y - 0.015, z - 0.001, z + 0.018),
        (-HALF_X + 0.015, -HALF_X + 0.020, -INNER_Y, INNER_Y, z - 0.001, z + 0.014),
        (HALF_X - 0.020, HALF_X - 0.015, -INNER_Y, INNER_Y, z - 0.001, z + 0.014),
    ]
    boxes("TraySurface", shelf, sheet_material, sheet, bevel=0)
    boxes("SideAndRearStops", shelf, sheet_material, stops, bevel=0.001)
    parts = [(f"Shelf{index:02}_Deck", sheet[0])]
    parts.extend((f"Shelf{index:02}_SideDeck{i}", b) for i, b in enumerate(sheet[1:], 1))
    parts.extend((f"Shelf{index:02}_Beam{i}", b) for i, b in enumerate(frame, 1))
    parts.extend((f"Shelf{index:02}_Stop{i}", b) for i, b in enumerate(stops, 1))
    return parts


def build_casters(parent, hardware, tire, hub):
    wheels, mounts = [], []
    for side_x in (-1, 1):
        for side_y in (-1, 1):
            index = len(wheels) + 1
            cx = side_x * (HALF_X - 0.030)
            pivot_y = side_y * (HALF_Y - 0.033)
            wheel_y = pivot_y - side_y * 0.018
            caster = empty(f"Caster{index:02}", parent)
            plate = (cx - 0.026, cx + 0.026, pivot_y - 0.027, pivot_y + 0.027,
                     CASTER_PLATE_BOTTOM, CASTER_PLATE_BOTTOM + 0.007)
            collar = turned_part((cx, pivot_y, 0), "Z",
                                 [(0.077, 0.017), (0.080, 0.022), (0.099, 0.022)])
            forks = [
                (cx + offset - 0.0028, cx + offset + 0.0028,
                 min(pivot_y, wheel_y) - 0.012, max(pivot_y, wheel_y) + 0.012, 0.027, 0.085)
                for offset in (-0.019, 0.019)
            ]
            if side_y == -1:
                forks.append((cx - 0.012, cx + 0.012, wheel_y - 0.046, wheel_y - 0.022,
                              0.058, 0.064))

            mesh_object("SwivelAndFork", caster, hardware,
                        [cuboid(part) for part in (plate, *forks)] + [collar], 0.002)
            wheel_center = (cx, wheel_y, WHEEL_RADIUS)
            wheel_profile = [(-0.0155, 0.036), (-0.014, 0.0408), (-0.010, WHEEL_RADIUS),
                             (0.010, WHEEL_RADIUS), (0.014, 0.0408), (0.0155, 0.036)]
            hub_profile = [(-0.0175, 0.020), (-0.0165, 0.027), (0.0165, 0.027), (0.0175, 0.020)]
            axle_profile = [(-0.0235, 0.006), (0.0235, 0.006)]
            mesh_object("Tread", caster, tire, [turned_part(wheel_center, "X", wheel_profile)], 0, True)
            mesh_object("Hub", caster, hub, [turned_part(wheel_center, "X", hub_profile)], 0, True)
            mesh_object("Axle", caster, hardware, [turned_part(wheel_center, "X", axle_profile)], 0, True)
            wheels.append(wheel_center)
            mounts.append((f"Caster{index:02}_Mount", plate))
    return wheels, mounts


def add_collision(stage, root, parts, wheels):
    scope = UsdGeom.Scope.Define(stage, root.GetPath().AppendChild("Colliders"))
    UsdGeom.Imageable(scope).CreatePurposeAttr(UsdGeom.Tokens.guide)
    surface = UsdShade.Material.Define(stage, root.GetPath().AppendChild("PhysicsMaterial"))
    physical = UsdPhysics.MaterialAPI.Apply(surface.GetPrim())
    physical.CreateStaticFrictionAttr(0.42)
    physical.CreateDynamicFrictionAttr(0.32)
    physical.CreateRestitutionAttr(0.04)

    def bind(prim):
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(surface, materialPurpose="physics")

    for name, bounds in parts:
        x0, x1, y0, y1, z0, z1 = bounds
        cube = UsdGeom.Cube.Define(stage, scope.GetPath().AppendChild(name))
        cube.CreateSizeAttr(1)
        cube.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
        cube.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        cube.AddScaleOp().Set(Gf.Vec3f(x1 - x0, y1 - y0, z1 - z0))
        bind(cube.GetPrim())

    for index, center in enumerate(wheels, 1):
        cylinder = UsdGeom.Cylinder.Define(stage, scope.GetPath().AppendChild(f"Wheel{index:02}"))
        half_width = 0.0155
        cylinder.CreateAxisAttr(UsdGeom.Tokens.x)
        cylinder.CreateRadiusAttr(WHEEL_RADIUS)
        cylinder.CreateHeightAttr(2 * half_width)
        cylinder.CreateExtentAttr([(-half_width, -WHEEL_RADIUS, -WHEEL_RADIUS),
                                   (half_width, WHEEL_RADIUS, WHEEL_RADIUS)])
        cylinder.AddTranslateOp().Set(Gf.Vec3d(*center))
        bind(cylinder.GetPrim())


def export_usd(destination, root_object, parts, wheels):
    # Keep Blender's shared materials under the referenceable USD wrapper.
    for obj in root_object.children:
        obj.parent = None
    bpy.data.objects.remove(root_object, do_unlink=True)
    with TemporaryDirectory() as directory:
        intermediate = Path(directory) / "rack.usda"
        bpy.ops.wm.usd_export(filepath=str(intermediate), root_prim_path=f"/{ROOT_NAME}",
                              export_cameras=False, export_lights=False,
                              generate_preview_surface=True, generate_materialx_network=False,
                              export_custom_properties=False)
        stage = Usd.Stage.Open(str(intermediate))
        root = stage.GetPrimAtPath(f"/{ROOT_NAME}")
        stage.SetDefaultPrim(root)
        Usd.ModelAPI(root).SetKind(Kind.Tokens.component)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
        root.CreateAttribute("rack:shelfSurfaceHeights", Sdf.ValueTypeNames.DoubleArray,
                             custom=True).Set(Vt.DoubleArray(SHELF_HEIGHTS))
        add_collision(stage, root, parts, wheels)
        if not stage.GetRootLayer().Export(str(destination)):
            raise RuntimeError(f"USD export failed: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    args.output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "CENTIMETERS"
    enamel = shader("Light gray rack frame", (0.61, 0.64, 0.63), 0.37, 0.15)
    sheet = shader("Satin galvanized trays", (0.47, 0.50, 0.50), 0.42, 0.57)
    hardware = shader("Zinc caster brackets", (0.38, 0.42, 0.44), 0.32, 0.72)
    tire = shader("Charcoal caster tread", (0.036, 0.043, 0.046), 0.69)
    hub = shader("Gray caster hubs", (0.24, 0.27, 0.29), 0.46, 0.22)
    root = empty(ROOT_NAME)
    structure = empty("Frame", root)

    posts = [
        (x0, x0 + POST_SIZE, y0, y0 + POST_SIZE, CASTER_PLATE_BOTTOM + 0.006, HEIGHT)
        for x0 in (-HALF_X, INNER_X) for y0 in (-HALF_Y, INNER_Y)
    ]
    guard = perimeter(HEIGHT - GUARD_HEIGHT, HEIGHT, 0.035, HALF_X - 0.001, HALF_Y - 0.001)
    mid = SHELF_HEIGHTS[-1] + 0.090
    guard.extend([
        (-HALF_X + 0.008, -HALF_X + 0.033, -INNER_Y, INNER_Y, mid, mid + 0.021),
        (HALF_X - 0.033, HALF_X - 0.008, -INNER_Y, INNER_Y, mid, mid + 0.021),
    ])
    boxes("CornerUprights", structure, enamel, posts, bevel=0.002)
    boxes("TopRails", structure, enamel, guard, bevel=0.0014)

    parts = [(f"Upright{i}", b) for i, b in enumerate(posts, 1)]
    parts.extend((f"TopRail{i}", b) for i, b in enumerate(guard, 1))
    for i, z in enumerate(SHELF_HEIGHTS, 1):
        parts.extend(build_shelf(i, z, root, enamel, sheet))
    wheels, caster_mounts = build_casters(empty("Casters", root), hardware, tire, hub)
    parts.extend(caster_mounts)

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.color_type = "MATERIAL"
                view.overlay.show_floor = False
                view.overlay.show_axis_x = False
                view.overlay.show_axis_y = False
                view.region_3d.view_location = (0, 0, HEIGHT / 2)
                view.region_3d.view_distance = 3.0
                view.region_3d.view_rotation = Vector((0.53, -0.88, 0.40)).to_track_quat("Z", "Y")
    bpy.context.view_layer.objects.active = root
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output / "dispatch_rack.blend"), compress=True)
    export_usd(args.output / "dispatch_rack.usd", root, parts, wheels)


if __name__ == "__main__":
    main()
