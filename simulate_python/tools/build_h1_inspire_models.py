"""Build fixed-base H1/H1-2 MuJoCo scenes with Inspire RH56 hands."""
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from unitree_robots.g1.inspire_build.merge_g1_inspire import DDS_ORDER, MIMICS, load_hand

ROBOTS = {
    "h1": ("h1/h1.xml", "assets", "left_elbow_link_ball_hand", "right_elbow_link_ball_hand"),
    "h1_2": ("h1_2/h1_2_handless.xml", "meshes", "left_wrist_yaw_link", "right_wrist_yaw_link"),
}
MOUNT = {"left": "0.707106781 0 0 0.707106781", "right": "0 0.707106781 -0.707106781 0"}

def build(robot, source, meshdir, left_parent, right_parent):
    tree = ET.parse(ROOT / "unitree_robots" / source)
    root = tree.getroot()
    root.set("model", f"{robot}_inspire_fixed")
    pelvis = root.find(".//body[@name='pelvis']")
    if pelvis is None:
        pelvis = root.find(".//body[@name='pelvis_link']")
    for joint in list(pelvis.findall("joint")):
        if joint.get("type") == "free" or joint.get("name") == "floating_base_joint":
            pelvis.remove(joint)
    asset = root.find("asset")
    for side, parent_name in (("left", left_parent), ("right", right_parent)):
        meshes, hand = load_hand(side)
        for geom in hand.iter("geom"):
            if geom.get("type") is None:
                geom.set("type", "sphere")
        target_mesh_dir = ROOT / "unitree_robots" / robot / meshdir
        for mesh in meshes:
            mesh_file = Path(mesh.get("file")).name
            shutil.copy2(ROOT / "unitree_robots/g1/meshes" / mesh_file, target_mesh_dir / mesh_file)
            mesh.set("file", mesh_file)
            mesh.attrib.pop("content_type", None)
            asset.append(mesh)
        parent = root.find(f".//body[@name='{parent_name}']")
        if robot == "h1":
            for geom in list(parent.findall("geom")):
                parent.remove(geom)
        hand.set("pos", "0.054 0 0")
        hand.set("quat", MOUNT[side])
        parent.append(hand)
    actuator = root.find("actuator")
    for joint_name, lower, upper in DDS_ORDER:
        ET.SubElement(actuator, "position", {
            "name": joint_name.removesuffix("_joint"), "joint": joint_name,
            "kp": "1.0", "kv": "0.05", "ctrlrange": f"{lower} {upper}",
            "forcerange": "-1 1",
        })
    equality = ET.SubElement(root, "equality")
    for dependent, driver, multiplier in MIMICS:
        ET.SubElement(equality, "joint", {
            "joint1": dependent, "joint2": driver,
            "polycoef": f"0 {multiplier} 0 0 0",
        })
    model_path = ROOT / "unitree_robots" / robot / f"{robot}_inspire_fixed.xml"
    ET.indent(tree, space="  ")
    tree.write(model_path)
    scene = ET.Element("mujoco", {"model": f"{robot}_inspire_fixed_scene"})
    ET.SubElement(scene, "include", {"file": model_path.name})
    world = ET.SubElement(scene, "worldbody")
    ET.SubElement(world, "geom", {"name": "floor", "type": "plane", "size": "0 0 0.05"})
    ET.indent(scene, space="  ")
    ET.ElementTree(scene).write(ROOT / "unitree_robots" / robot / "scene_inspire_fixed.xml")

if __name__ == "__main__":
    for name, args in ROBOTS.items():
        build(name, *args)
