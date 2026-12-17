"""Build the Blender source and single-file USD.

blender --background --python-exit-code 1 --python build_crate.py
"""

import argparse
from math import cos, pi, sin, sqrt
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy
from mathutils import Matrix, Vector
from pxr import Gf, Kind, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


# Dimensions are in meters. Z=0 is the contact plane of the underside lattice.
LENGTH = 0.400
WIDTH = 0.297
BODY_HEIGHT = 0.131
GRID_DEPTH = 0.010
RIM_WIDTH = 0.016
TOP = GRID_DEPTH + BODY_HEIGHT
RIM_BOTTOM = TOP - 0.0027
BASE_TOP = GRID_DEPTH + 0.0026
FLOOR = GRID_DEPTH + 0.004
MOUTH = (LENGTH / 2 - RIM_WIDTH, WIDTH / 2 - RIM_WIDTH)
MASS_KG = 1.0

# (half-length, half-width, corner radius, height)
BASE = (0.1965, 0.1450, 0.0115, GRID_DEPTH)
RIM = (LENGTH / 2, WIDTH / 2, 0.0115, TOP)
WALL_BOTTOM = (MOUTH[0] - 0.0013, MOUTH[1] - 0.0013, 0.0080, BASE_TOP)
WALL_TOP = (MOUTH[0] + 0.0030, MOUTH[1] + 0.0030, 0.0080, RIM_BOTTOM)
INSIDE_TOP = (*MOUTH, 0.0050, TOP)
INSIDE_BOTTOM = (MOUTH[0] - 0.0042, MOUTH[1] - 0.0042, 0.0050, FLOOR + 0.0016)
GRID_EDGE = (0.1824, 0.1309, 0.007, 0.0)
GRID_CELLS = (38, 28)
GRID_PITCH = tuple(2 * half_span / cells for half_span, cells in zip(GRID_EDGE[:2], GRID_CELLS))
GRID_RIB = 0.00122
ARC_STEPS = 8

BLUE = (0.0035, 0.243, 0.59)
PRINT = (0.88, 0.83, 0.70)
DEFAULT_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"


def at_height(profile, z):
    return (*profile[:3], z)


def lerp_profile(bottom, top, z):
    t = (z - bottom[3]) / (top[3] - bottom[3])
    return (*(lo + (hi - lo) * t for lo, hi in zip(bottom[:3], top[:3])), z)


def outline(profile):
    x, y, radius, z = profile
    points = []
    for quadrant, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for step in range(ARC_STEPS + 1):
            angle = (quadrant + step / ARC_STEPS) * pi / 2
            points.append((sx * (x - radius) + radius * cos(angle),
                           sy * (y - radius) + radius * sin(angle), z))
    return points


def rectangle(x0, x1, y0, y1, z):
    return [(x1, y1, z), (x0, y1, z), (x0, y0, z), (x1, y0, z)]


def loft(rings, closed_profile=False):
    """Connect outline loops ordered along the solid's cross-section."""
    size = len(rings[0])
    connections = len(rings) if closed_profile else len(rings) - 1
    points = [vertex for ring in rings for vertex in ring]
    faces = [
        (row * size + i, row * size + (i + 1) % size,
         ((row + 1) % len(rings)) * size + (i + 1) % size,
         ((row + 1) % len(rings)) * size + i)
        for row in range(connections)
        for i in range(size)
    ]
    if not closed_profile:
        faces.extend((tuple(reversed(range(size))), tuple(range(len(points) - size, len(points)))))
    return points, faces


def box(x0, x1, y0, y1, z0, z1):
    return loft([rectangle(x0, x1, y0, y1, z) for z in (z0, z1)])


def merge_meshes(meshes):
    points, faces = [], []
    for vertices, polygons in meshes:
        faces.extend(tuple(i + len(points) for i in face) for face in polygons)
        points.extend(vertices)
    return points, faces


def ring_band(outer, inner, z0, z1):
    profiles = (at_height(outer, z0), at_height(outer, z1),
                at_height(inner, z1), at_height(inner, z0))
    return loft([outline(profile) for profile in profiles], closed_profile=True)


def tube(x, y, outside, inside, low, high):
    rings = [
        [(x + r * cos(i * pi / 16), y + r * sin(i * pi / 16), z) for i in range(32)]
        for r, z in ((outside, low), (outside, high), (inside, high), (inside, low))
    ]
    return loft(rings, closed_profile=True)


def side_point(side, along, depth, z):
    x, y = ((depth, along), (-along, depth), (-depth, -along), (along, -depth))[side]
    return x, y, z


def side_prism(side, along_min, along_max, z0, z1, depth_at):
    rings = []
    for z in (z0, z1):
        inner, outer = depth_at(z)
        rings.append([side_point(side, u, d, z) for d, u in
                      ((outer, along_max), (inner, along_max),
                       (inner, along_min), (outer, along_min))])
    return loft(rings)


def band_colliders(profiles):
    """Partition a rounded ring into four straight strips and eight corner sectors."""
    outer_low, outer_high, inner_high, inner_low = map(outline, profiles)
    stride = ARC_STEPS + 1
    for q in range(4):
        start = q * stride
        last = start + ARC_STEPS
        next_start = ((q + 1) % 4) * stride
        for indices in (list(range(start, start + ARC_STEPS // 2 + 1)),
                        list(range(start + ARC_STEPS // 2, last + 1)),
                        [last, next_start]):
            lower = [outer_low[i] for i in indices] + [inner_low[i] for i in reversed(indices)]
            upper = [outer_high[i] for i in indices] + [inner_high[i] for i in reversed(indices)]
            yield loft([lower, upper])


def material(name, color, roughness):
    result = bpy.data.materials.new(name)
    result.diffuse_color = (*color, 1)
    result.use_nodes = True
    shader = result.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    return result


def visual(name, geometry, parent, surface, bevel=0.00025):
    vertices, faces = geometry
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    if surface is not None:
        mesh.materials.append(surface)
    if bevel:
        for face in mesh.polygons:
            face.use_smooth = True
        rounded = obj.modifiers.new("Molded edges", "BEVEL")
        rounded.width = bevel
        rounded.segments = 3
        rounded.limit_method = "ANGLE"
        rounded.harden_normals = True
        normals = obj.modifiers.new("Weighted surface normals", "WEIGHTED_NORMAL")
        normals.keep_sharp = True
    return obj


def cut_holes(shell):
    holes = []
    for side in range(4):
        for along in (-1, 1):
            station = along * (0.043 if side % 2 == 0 else 0.056)
            depth = BASE[side % 2] - 0.007
            holes.append(side_prism(side, station - 0.003, station + 0.003,
                                    GRID_DEPTH - 0.002, BASE_TOP + 0.003,
                                    lambda z: (depth - 0.003, depth + 0.003)))
    for sign in (-1, 1):
        for y in (-0.096, 0.0, 0.096):
            x = sign * (LENGTH / 2 - RIM_WIDTH * 0.38)
            holes.append(loft([
                [(x + 0.002 * cos(i * pi / 12), y + 0.002 * sin(i * pi / 12), z)
                 for i in range(24)] for z in (RIM_BOTTOM - 0.002, TOP + 0.002)
            ]))
    cutters = visual("Hole cutters", merge_meshes(holes), shell.parent, None, bevel=0)
    boolean = shell.modifiers.new("Molded flange holes", "BOOLEAN")
    boolean.operation = "DIFFERENCE"
    boolean.object = cutters
    shell.modifiers.move(len(shell.modifiers) - 1, 0)
    bpy.context.view_layer.objects.active = shell
    bpy.ops.object.modifier_apply(modifier=boolean.name)
    bpy.data.objects.remove(cutters, do_unlink=True)


def make_shell(root, plastic):
    inner_fillet = (INSIDE_BOTTOM[0] - 0.0016, INSIDE_BOTTOM[1] - 0.0016, 0.0034, FLOOR)
    profiles = [
        BASE, at_height(BASE, BASE_TOP), WALL_BOTTOM, WALL_TOP,
        at_height(RIM, RIM_BOTTOM), RIM, INSIDE_TOP, INSIDE_BOTTOM, inner_fillet,
    ]
    shell = visual("Shell", loft([outline(profile) for profile in profiles]),
                   root, plastic, bevel=0.00042)
    cut_holes(shell)


def corner_shelf(quadrant, z, long_leg, short_leg):
    outer = lerp_profile(BASE, RIM, z)
    inset = lerp_profile(WALL_BOTTOM, WALL_TOP, z)
    inset = (inset[0] - 0.0005, inset[1] - 0.0005, inset[2] - 0.0005, z)
    stride = ARC_STEPS + 1
    a = quadrant * stride
    sx, sy = ((1, 1), (-1, 1), (-1, -1), (1, -1))[quadrant]

    def edge(profile):
        x, y = profile[:2]
        ends = [(sx * x, sy * short_leg, z), (sx * long_leg, sy * y, z)]
        first = quadrant % 2
        return [ends[first], *outline(profile)[a:a + stride], ends[1 - first]]

    polygon = edge(outer) + edge(inset)[::-1]
    return loft([[(x, y, h) for x, y, _ in polygon] for h in (z - 0.001, z + 0.001)])


def make_side_details(root, plastic):
    braces, shelves, grip, clips = [], [], [], []
    grip_colliders = []
    for side in range(4):
        axis = side % 2

        def wall_at(z):
            return lerp_profile(WALL_BOTTOM, WALL_TOP, z)[axis]

        def edge_at(z):
            return lerp_profile(BASE, RIM, z)[axis]

        stations = (-0.103, 0.103) if axis == 0 else (-0.165, -0.117, 0.117, 0.165)
        for along in stations:
            braces.append(side_prism(
                side, along - 0.0012, along + 0.0012, BASE_TOP - 0.0003, RIM_BOTTOM + 0.0002,
                lambda z: (wall_at(z) - 0.0006, edge_at(z) - 0.0006),
            ))

        if axis == 0:
            grip.append(side_prism(side, -0.102, 0.102, TOP - 0.0148, TOP - 0.0124,
                                   lambda z: (wall_at(z) - 0.0007, RIM[axis] - 0.0009)))
            grip_colliders.append(grip[-1])
            grip.append(side_prism(side, -0.081, 0.081, TOP - 0.0137, RIM_BOTTOM + 0.0002,
                                   lambda z: (RIM[axis] - 0.0031, RIM[axis] - 0.0010)))
            grip_colliders.append(grip[-1])
            for along in (-0.081, 0.081):
                grip.append(side_prism(side, along - 0.001, along + 0.001,
                                       TOP - 0.014, RIM_BOTTOM + 0.0002,
                                       lambda z: (wall_at(z) - 0.0007, RIM[axis] - 0.0009)))

        clip_location = 0.079 if axis == 0 else 0.096
        for along in (-clip_location, clip_location):
            clips.append(side_prism(side, along - 0.012, along + 0.012, BASE_TOP - 0.0005,
                                    BASE_TOP + 0.0027,
                                    lambda z: (wall_at(z) - 0.0008, wall_at(z) + 0.0065)))
        clips.append(side_prism(side, -0.004, 0.004, BASE_TOP + 0.002, BASE_TOP + 0.006,
                                lambda z: (wall_at(z) - 0.0008, wall_at(z) + 0.0034)))

    for quadrant in range(4):
        a = pi * (quadrant * 0.5 + 0.25)
        ca, sa = cos(a), sin(a)
        sx, sy = (1 if ca > 0 else -1), (1 if sa > 0 else -1)
        rings = []
        for z in (BASE_TOP - 0.0003, RIM_BOTTOM + 0.0002):
            outer = lerp_profile(BASE, RIM, z)
            inner = lerp_profile(WALL_BOTTOM, WALL_TOP, z)
            centers = [(sx * (x - r) + ca * (r - 0.0006),
                        sy * (y - r) + sa * (r - 0.0006)) for x, y, r, _ in (outer, inner)]
            rings.append([(x - sa * t, y + ca * t, z) for (x, y), t in
                          ((centers[0], 0.001), (centers[1], 0.001),
                           (centers[1], -0.001), (centers[0], -0.001))])
        braces.append(loft(rings))
        shelves.append(corner_shelf(quadrant, TOP - 0.029, 0.116, 0.102))
        shelves.append(corner_shelf(quadrant, BASE_TOP + 0.017, 0.164, 0.102))

    for name, pieces, bevel in (("VerticalRibs", braces, 0.00027),
                                ("CornerShelves", shelves, 0.00028),
                                ("ShortSideGrip", grip, 0.00037),
                                ("BaseClips", clips, 0.0006)):
        visual(name, merge_meshes(pieces), root, plastic, bevel=bevel)
    return braces + grip_colliders


def uncovered_spans(low, high, exclusions):
    for start, end in sorted(exclusions):
        if start >= high:
            break
        if start > low:
            yield low, start
        low = max(low, end)
    if low < high:
        yield low, high


def make_grid(root, plastic):
    gx, gy, _, _ = GRID_EDGE
    nx, ny = GRID_CELLS
    pitch_x, pitch_y = GRID_PITCH
    rib = GRID_RIB
    bosses = [(x, y, 0.007) for x in (-2.5 * pitch_x, 2.5 * pitch_x)
              for y in (-1.6 * pitch_y, 1.6 * pitch_y)]
    pads = (-10 * pitch_x, 0.0, 10 * pitch_x)
    pieces = []

    def ribs(stations, pitch, span, axis):
        for index in stations:
            u = index * pitch
            exclusions = []
            for cx, cy, radius in bosses:
                u_center, v_center = (cx, cy) if axis == 0 else (cy, cx)
                if abs(u - u_center) < radius - rib:
                    v = sqrt((radius - 0.00055) ** 2 - (u - u_center) ** 2)
                    exclusions.append((v_center - v, v_center + v))
            for cx in pads:
                u_center, v_center = (cx, 0.0) if axis == 0 else (0.0, cx)
                tangent_pitch, span_pitch = (pitch_x, pitch_y) if axis == 0 else (pitch_y, pitch_x)
                if abs(u - u_center) < tangent_pitch / 2:
                    exclusions.append((v_center - span_pitch + 0.0003, v_center + span_pitch - 0.0003))
            for low, high in uncovered_spans(-span + 0.0005, span - 0.0005, exclusions):
                if axis == 0:
                    pieces.append(box(u - rib / 2, u + rib / 2, low, high, 0, GRID_DEPTH + 0.0004))
                else:
                    pieces.append(box(low, high, u - rib / 2, u + rib / 2, 0.00012, GRID_DEPTH + 0.0004))

    ribs(range(1 - nx // 2, nx // 2), pitch_x, gy, 0)
    ribs(range(1 - ny // 2, ny // 2), pitch_y, gx, 1)
    inner = (gx - 0.0018, gy - 0.0018, GRID_EDGE[2] - 0.0018, 0)
    pieces.append(ring_band(GRID_EDGE, inner, 0.0, GRID_DEPTH + 0.0006))
    for x, y, radius in bosses:
        pieces.append(tube(x, y, radius, radius - 0.00135, 0.0006, GRID_DEPTH + 0.0006))
    for x in pads:
        pieces.append(box(x - pitch_x, x + pitch_x, -pitch_y, pitch_y,
                          0.0045, GRID_DEPTH + 0.0005))
    pieces.append(tube(0, 0, 0.0047, 0.0033, 0.0011, 0.0054))
    visual("UndersideLattice", merge_meshes(pieces), root, plastic, bevel=0.00009)


def make_label(root, surface, font):
    text = bpy.data.curves.new("Assembly label", "FONT")
    text.body = "组装小件专用"
    text.font = bpy.data.fonts.load(str(font), check_existing=True)
    text.align_x = "CENTER"
    text.align_y = "CENTER"
    text.resolution_u = 7
    obj = bpy.data.objects.new("FrontMarking", text)
    bpy.context.collection.objects.link(obj)
    obj.parent = root
    text.materials.append(surface)
    bpy.context.view_layer.update()
    if obj.dimensions.x == 0:
        raise RuntimeError("The selected font could not render the crate label")
    text.size *= 0.086 / obj.dimensions.x
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.view_layer.objects.active
    z = 0.100
    d = lerp_profile(WALL_BOTTOM, WALL_TOP, z)[1]
    slope = (WALL_TOP[1] - WALL_BOTTOM[1]) / (WALL_TOP[3] - WALL_BOTTOM[3])
    obj.matrix_basis = Matrix((
        (1, 0, 0, 0),
        (0, -slope, -1, -d - 0.00012),
        (0, 1, -slope, z),
        (0, 0, 0, 1),
    ))


def add_colliders(stage, root_prim, details):
    root = root_prim.GetPath()
    space = UsdGeom.Scope.Define(stage, root.AppendChild("Colliders"))
    UsdGeom.Imageable(space).CreatePurposeAttr(UsdGeom.Tokens.guide)
    collision_path = space.GetPath()
    material_path = root.AppendChild("PhysicsMaterial")
    plastic = UsdShade.Material.Define(stage, material_path)
    physical = UsdPhysics.MaterialAPI.Apply(plastic.GetPrim())
    physical.CreateStaticFrictionAttr(0.55)
    physical.CreateDynamicFrictionAttr(0.42)
    physical.CreateRestitutionAttr(0.05)

    floor_low = at_height(WALL_BOTTOM, GRID_DEPTH)
    floor_high = at_height(WALL_BOTTOM, FLOOR)
    rim_inner_low = lerp_profile(INSIDE_BOTTOM, INSIDE_TOP, RIM_BOTTOM)
    wall_inner_low = at_height(INSIDE_BOTTOM, BASE_TOP)
    grid_inner = (GRID_EDGE[0] - 0.0018, GRID_EDGE[1] - 0.0018, GRID_EDGE[2] - 0.0018, 0)
    half_rib = GRID_RIB / 2
    # Keep the perimeter and representative ribs at their actual contact heights.
    underside_support = [
        box(x - half_rib, x + half_rib, -GRID_EDGE[1], GRID_EDGE[1], 0, GRID_DEPTH)
        for x in (i * GRID_PITCH[0] for i in (-12, -4, 4, 12))
    ] + [
        box(-GRID_EDGE[0], GRID_EDGE[0], y - half_rib, y + half_rib, 0.00012, GRID_DEPTH)
        for y in (i * GRID_PITCH[1] for i in (-9, 9))
    ]
    groups = [
        ("Floor", [loft([outline(floor_low), outline(floor_high)])]),
        ("Wall", band_colliders((WALL_BOTTOM, WALL_TOP, rim_inner_low, wall_inner_low))),
        ("Rim", band_colliders((at_height(RIM, RIM_BOTTOM), RIM, INSIDE_TOP, rim_inner_low))),
        ("BaseFlange", band_colliders((BASE, at_height(BASE, BASE_TOP), WALL_BOTTOM, floor_low))),
        ("UndersideRail", band_colliders((GRID_EDGE, at_height(GRID_EDGE, GRID_DEPTH),
                                         at_height(grid_inner, GRID_DEPTH), grid_inner))),
        ("UndersideSupport", underside_support),
        ("SideDetail", details),
    ]
    for name, pieces in groups:
        for index, (vertices, faces) in enumerate(pieces, 1):
            mesh = UsdGeom.Mesh.Define(stage, collision_path.AppendChild(f"{name}_{index:02}"))
            points = Vt.Vec3fArray([Gf.Vec3f(*vertex) for vertex in vertices])
            mesh.CreatePointsAttr(points)
            mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
            mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
            mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            prim = mesh.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(plastic, materialPurpose="physics")


def export_usd(destination, root_object, details):
    # Blender's export wrapper keeps the shared materials inside the referenceable asset root.
    for obj in root_object.children:
        obj.parent = None
    bpy.data.objects.remove(root_object, do_unlink=True)
    with TemporaryDirectory() as directory:
        intermediate = Path(directory) / "crate.usda"
        bpy.ops.wm.usd_export(filepath=str(intermediate), root_prim_path="/DispatchCrate",
                              export_cameras=False, export_lights=False, export_materials=True,
                              generate_preview_surface=True, generate_materialx_network=False,
                              export_subdivision="BEST_MATCH", export_custom_properties=False)
        stage = Usd.Stage.Open(str(intermediate))
        root = stage.GetPrimAtPath("/DispatchCrate")
        stage.SetDefaultPrim(root)
        Usd.ModelAPI(root).SetKind(Kind.Tokens.component)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
        UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(MASS_KG)
        add_colliders(stage, root, details)
        if not stage.GetRootLayer().Export(str(destination)):
            raise RuntimeError(f"USD export failed: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--font", type=Path, default=Path(DEFAULT_FONT))
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    args.output.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "CENTIMETERS"
    plastic = material("Blue molded plastic", BLUE, 0.35)
    print_color = material("Warm white print", PRINT, 0.58)
    root = bpy.data.objects.new("DispatchCrate", None)
    bpy.context.collection.objects.link(root)
    make_shell(root, plastic)
    details = make_side_details(root, plastic)
    make_grid(root, plastic)
    make_label(root, print_color, args.font)

    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    bpy.context.view_layer.objects.active = root
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.color_type = "MATERIAL"
                view.clip_end = 25
                view.clip_start = 0.001
                view.overlay.show_floor = False
                view.overlay.show_axis_x = False
                view.overlay.show_axis_y = False
                view.region_3d.view_location = (0, 0, TOP / 2)
                view.region_3d.view_distance = 0.67
                direction = Vector((0.53, -0.80, 0.55))
                view.region_3d.view_rotation = direction.to_track_quat("Z", "Y")

    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output / "dispatch_crate.blend"), compress=True)
    export_usd(args.output / "dispatch_crate.usd", root, details)


if __name__ == "__main__":
    main()
