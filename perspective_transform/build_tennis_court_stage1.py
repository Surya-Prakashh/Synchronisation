"""
STAGE 1: Approximate 3D tennis-court reconstruction in Blender
==============================================================

Creates:
- Regulation-size tennis court (doubles and singles lines)
- Clay court surface
- Net, net posts and simple net mesh
- Simple perimeter fence / background walls
- Lighting and a virtual camera at the opposite baseline
- A rendered still and a .blend project

This is a manually dimensioned 3D approximation, not an automatic
reconstruction of unseen geometry from the fixed-camera video.

Run:
    blender --background --python build_tennis_court.py

Or open Blender > Scripting > Open this file > Run Script.

Optional:
    Set REFERENCE_FRAME to an extracted frame from your video.
    The script adds it as a non-rendering image reference in the scene.
"""

import bpy
import math
import os
from mathutils import Vector

# ---------------- USER CONFIGURATION ----------------

OUTPUT_DIR = os.path.abspath(bpy.path.abspath("//tennis_stage1_output"))
BLEND_FILE = "tennis_court_stage1.blend"
RENDER_FILE = "tennis_court_opposite_camera.png"

# Optional extracted video frame. Use an absolute path.
REFERENCE_FRAME = ""  # Example: r"C:\tennis_project\stage1_reference_frame.png"

# Regulation court dimensions (metres)
COURT_LENGTH = 23.77
DOUBLES_WIDTH = 10.97
SINGLES_WIDTH = 8.23
SERVICE_LINE_FROM_NET = 6.40
BASELINE_EXTRA = 3.0
SIDELINE_EXTRA = 3.0

# Virtual Camera B: opposite baseline view
CAMERA_LOCATION = (0.0, -18.0, 8.0)
CAMERA_TARGET = (0.0, 0.0, 0.0)
CAMERA_LENS_MM = 42

# Output
RENDER_RESOLUTION_X = 1280
RENDER_RESOLUTION_Y = 720
RENDER_PERCENT = 100

# ----------------------------------------------------


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials,
                       bpy.data.cameras, bpy.data.lights):
        # Leave cleanup to Blender's orphan purge after objects are removed.
        pass


def make_material(name, color, roughness=0.85):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def add_cube(name, location, scale, material, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if material:
        obj.data.materials.append(material)
    if bevel > 0:
        mod = obj.modifiers.new("Soft_edges", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    return obj


def add_line(name, p1, p2, width, material, z=0.035):
    """Create a rectangular court marking between two XY points."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.sqrt(dx * dx + dy * dy)
    angle = math.atan2(dy, dx)
    obj = add_cube(
        name,
        ((x1 + x2) / 2, (y1 + y2) / 2, z),
        (length, width, 0.025),
        material
    )
    obj.rotation_euler[2] = angle
    return obj


def add_court(court_mat, line_mat):
    half_l = COURT_LENGTH / 2
    half_dw = DOUBLES_WIDTH / 2
    half_sw = SINGLES_WIDTH / 2
    service_y = SERVICE_LINE_FROM_NET
    outer_l = half_l + BASELINE_EXTRA
    outer_w = half_dw + SIDELINE_EXTRA

    # Clay base and surrounding run-off.
    add_cube(
        "Clay_Court_Base",
        (0, 0, -0.12),
        (DOUBLES_WIDTH + 2 * SIDELINE_EXTRA,
         COURT_LENGTH + 2 * BASELINE_EXTRA, 0.2),
        court_mat
    )

    # Doubles boundary and baselines.
    add_line("Baseline_North", (-half_dw, half_l), (half_dw, half_l), 0.05, line_mat)
    add_line("Baseline_South", (-half_dw, -half_l), (half_dw, -half_l), 0.05, line_mat)
    add_line("Doubles_Sideline_Left", (-half_dw, -half_l), (-half_dw, half_l), 0.05, line_mat)
    add_line("Doubles_Sideline_Right", (half_dw, -half_l), (half_dw, half_l), 0.05, line_mat)

    # Singles sidelines.
    add_line("Singles_Sideline_Left", (-half_sw, -half_l), (-half_sw, half_l), 0.045, line_mat)
    add_line("Singles_Sideline_Right", (half_sw, -half_l), (half_sw, half_l), 0.045, line_mat)

    # Service lines.
    add_line("Service_Line_North", (-half_sw, service_y), (half_sw, service_y), 0.045, line_mat)
    add_line("Service_Line_South", (-half_sw, -service_y), (half_sw, -service_y), 0.045, line_mat)

    # Centre service line.
    add_line("Center_Service_Line", (0, -service_y), (0, service_y), 0.04, line_mat)

    # Centre marks at both baselines.
    add_line("Center_Mark_North", (0, half_l - 0.10), (0, half_l + 0.10), 0.04, line_mat)
    add_line("Center_Mark_South", (0, -half_l - 0.10), (0, -half_l + 0.10), 0.04, line_mat)

    return outer_w, outer_l


def add_net(net_mat, post_mat):
    half_w = DOUBLES_WIDTH / 2
    net_y = 0.0
    center_h = 0.914
    post_h = 1.07

    # Net posts.
    for x, side in [(-half_w, "Left"), (half_w, "Right")]:
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=24, radius=0.055, depth=post_h,
            location=(x, net_y, post_h / 2)
        )
        post = bpy.context.object
        post.name = f"Net_Post_{side}"
        post.data.materials.append(post_mat)

    # Net ribbon: top cord and bottom cord.
    add_cube("Net_Top_Cord", (0, net_y, center_h), (DOUBLES_WIDTH, 0.035, 0.035), post_mat)
    add_cube("Net_Bottom_Cord", (0, net_y, 0.12), (DOUBLES_WIDTH, 0.025, 0.025), post_mat)

    # Net mesh as thin wires.
    wire_mat = net_mat
    x = -half_w
    while x <= half_w + 0.001:
        add_line_3d = add_cylinder_between(
            f"Net_Vertical_{x:.2f}",
            (x, net_y, 0.12),
            (x, net_y, center_h),
            0.006,
            wire_mat
        )
        x += 0.18

    z = 0.16
    while z < center_h:
        add_line_3d = add_cylinder_between(
            f"Net_Horizontal_{z:.2f}",
            (-half_w, net_y, z),
            (half_w, net_y, z),
            0.006,
            wire_mat
        )
        z += 0.12


def add_cylinder_between(name, start, end, radius, material):
    a = Vector(start)
    b = Vector(end)
    direction = b - a
    midpoint = (a + b) / 2
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=8, radius=radius, depth=direction.length, location=midpoint
    )
    obj = bpy.context.object
    obj.name = name
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = direction.to_track_quat("Z", "Y")
    obj.data.materials.append(material)
    return obj


def add_environment(outer_w, outer_l, fence_mat, wall_mat):
    # Simple fence perimeter: rear and side boundaries.
    fence_h = 4.0
    y_far = outer_l
    y_near = -outer_l
    x_left = -outer_w
    x_right = outer_w

    # Back fences and side fences as simple solid panels.
    add_cube("Fence_Far", (0, y_far, fence_h / 2),
             (2 * outer_w, 0.12, fence_h), fence_mat)
    add_cube("Fence_Left", (x_left, 0, fence_h / 2),
             (0.12, 2 * outer_l, fence_h), fence_mat)
    add_cube("Fence_Right", (x_right, 0, fence_h / 2),
             (0.12, 2 * outer_l, fence_h), fence_mat)

    # Low perimeter wall behind the far baseline.
    add_cube("Far_Back_Wall", (0, y_far + 0.25, 1.3),
             (2 * outer_w, 0.25, 2.6), wall_mat)


def add_camera_and_lighting():
    bpy.ops.object.camera_add(location=CAMERA_LOCATION)
    camera = bpy.context.object
    camera.name = "Camera_B_Opposite_End"
    target = Vector(CAMERA_TARGET)
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = CAMERA_LENS_MM
    camera.data.clip_end = 300
    bpy.context.scene.camera = camera

    # Main soft daylight.
    bpy.ops.object.light_add(type="AREA", location=(0, -4, 18))
    key = bpy.context.object
    key.name = "Large_Softbox"
    key.data.energy = 1800
    key.data.shape = "DISK"
    key.data.size = 14
    key.rotation_euler = (0, 0, 0)

    # Fill light.
    bpy.ops.object.light_add(type="AREA", location=(10, 8, 12))
    fill = bpy.context.object
    fill.name = "Fill_Light"
    fill.data.energy = 900
    fill.data.size = 10
    fill.rotation_euler = (math.radians(25), 0, math.radians(145))


def add_reference_image():
    if not REFERENCE_FRAME or not os.path.exists(REFERENCE_FRAME):
        print("No reference image added. Set REFERENCE_FRAME to an extracted frame if desired.")
        return

    image = bpy.data.images.load(REFERENCE_FRAME, check_existing=True)
    empty = bpy.data.objects.new("Original_Video_Reference_Image", None)
    empty.empty_display_type = "IMAGE"
    empty.data = image
    empty.empty_display_size = 8
    empty.location = (0, 0, 0.2)
    empty.hide_render = True
    bpy.context.collection.objects.link(empty)
    print("Added original frame as a non-rendering reference image.")


def setup_scene(output_dir):
    scene = bpy.context.scene
    engine_ids = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
    scene.render.engine = (
        "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engine_ids else "BLENDER_EEVEE"
    )
    scene.eevee.taa_render_samples = 64
    scene.render.resolution_x = RENDER_RESOLUTION_X
    scene.render.resolution_y = RENDER_RESOLUTION_Y
    scene.render.resolution_percentage = RENDER_PERCENT
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False

    # Background / world.
    world = bpy.data.worlds.new("Tennis_Studio_World") if not bpy.data.worlds else bpy.data.worlds[0]
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.16, 0.19, 0.22, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.6

    scene.render.filepath = os.path.join(output_dir, RENDER_FILE)
    scene.view_settings.view_transform = "AgX"


def main():
    ensure_dir(OUTPUT_DIR)
    clear_scene()

    clay = make_material("Clay_Red_Orange", (0.55, 0.19, 0.105))
    court_lines = make_material("Court_Lines_Off_White", (0.92, 0.90, 0.80))
    net_material = make_material("Net_Dark", (0.035, 0.045, 0.04))
    post_material = make_material("Net_Post_Metal", (0.18, 0.20, 0.21), 0.4)
    fence_material = make_material("Green_Fence", (0.035, 0.19, 0.13))
    wall_material = make_material("Concrete_Wall", (0.36, 0.38, 0.34))

    outer_w, outer_l = add_court(clay, court_lines)
    add_net(net_material, post_material)
    add_environment(outer_w, outer_l, fence_material, wall_material)
    add_camera_and_lighting()
    add_reference_image()
    setup_scene(OUTPUT_DIR)

    # Save .blend and render one preview image.
    blend_path = os.path.join(OUTPUT_DIR, BLEND_FILE)
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    bpy.ops.render.render(write_still=True)

    print("\\nSTAGE 1 COMPLETE")
    print("Blend project:", blend_path)
    print("Render:", os.path.join(OUTPUT_DIR, RENDER_FILE))


if __name__ == "__main__":
    main()
