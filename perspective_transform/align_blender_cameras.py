"""
Apply the calibrated Camera A pose and create a virtual opposite-baseline Camera B.

Run from the project folder:
    blender "tennis_stage1_output/tennis_court_stage1.blend" --python align_blender_cameras.py

Expected input:
    court_calibration.json

Output:
    tennis_stage1_output/tennis_court_calibrated.blend

Coordinate convention:
    Blender scene: X across court, Y along court, Z up.
    Calibration world points use the same convention.
"""

import bpy
import json
import os
import math
from mathutils import Matrix, Vector

CALIBRATION_JSON = "court_calibration.json"
OUTPUT_BLEND = "tennis_stage1_output/tennis_court_calibrated.blend"

# Set True to render the virtual opposite-end camera after setup.
RENDER_PREVIEW = True
PREVIEW_PATH = "tennis_stage1_output/camera_b_calibrated_preview.png"


def remove_camera(name):
    obj = bpy.data.objects.get(name)
    if obj:
        bpy.data.objects.remove(obj, do_unlink=True)


def create_camera(name, location, target, lens=42):
    bpy.ops.object.camera_add(location=location)
    cam = bpy.context.object
    cam.name = name
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.clip_end = 300
    return cam


def main():
    if not os.path.exists(CALIBRATION_JSON):
        raise FileNotFoundError(
            f"{CALIBRATION_JSON} not found. Run calibrate_tennis_court.py first."
        )

    with open(CALIBRATION_JSON, "r", encoding="utf-8") as f:
        cal = json.load(f)

    R_world_to_cv = Matrix(cal["rotation_world_to_camera"])
    t_world_to_cv = Vector(cal["tvec_world_to_camera"])
    camera_a_pos = -(R_world_to_cv.transposed() @ t_world_to_cv)

    # OpenCV camera axes: +X right, +Y down, +Z forward.
    # Blender camera local axes: +X right, +Y up, -Z forward.
    cv_to_blender_camera = Matrix((
        (1.0,  0.0,  0.0),
        (0.0, -1.0,  0.0),
        (0.0,  0.0, -1.0),
    ))
    R_camera_to_world = R_world_to_cv.transposed() @ cv_to_blender_camera

    remove_camera("Camera_A_Calibrated")
    remove_camera("Camera_B_Opposite_Baseline")

    # Camera A: pose estimated from the original video calibration.
    cam_a = bpy.data.cameras.new("Camera_A_Calibrated_Data")
    obj_a = bpy.data.objects.new("Camera_A_Calibrated", cam_a)
    bpy.context.collection.objects.link(obj_a)
    obj_a.location = camera_a_pos
    obj_a.rotation_euler = R_camera_to_world.to_euler()
    cam_a.lens = 42
    cam_a.clip_end = 300

    # Camera B: mirror Camera A's position through the court centre,
    # preserving height and moving to the opposite baseline.
    camera_b_pos = Vector((
        -camera_a_pos.x,
        -camera_a_pos.y,
        camera_a_pos.z
    ))
    cam_b = create_camera(
        "Camera_B_Opposite_Baseline",
        camera_b_pos,
        (0.0, 0.0, 0.0),
        lens=42
    )

    scene = bpy.context.scene
    scene.camera = cam_b
    scene.render.resolution_x = cal["image_width"]
    scene.render.resolution_y = cal["image_height"]
    scene.render.resolution_percentage = 100

    # Save calibrated scene.
    os.makedirs(os.path.dirname(OUTPUT_BLEND), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_BLEND)

    print("\nCAMERA SETUP COMPLETE")
    print("Estimated Camera A position:", tuple(round(v, 3) for v in camera_a_pos))
    print("Virtual Camera B position:", tuple(round(v, 3) for v in camera_b_pos))
    print("Saved:", OUTPUT_BLEND)

    if RENDER_PREVIEW:
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = os.path.abspath(PREVIEW_PATH)
        bpy.ops.render.render(write_still=True)
        print("Preview:", os.path.abspath(PREVIEW_PATH))


if __name__ == "__main__":
    main()
