"""Hardware independent MuJoCo checks for fixed base H1/H1-2 + RH56."""
import unittest
from pathlib import Path
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HANDS = [
    "R_pinky_proximal", "R_ring_proximal", "R_middle_proximal",
    "R_index_proximal", "R_thumb_proximal_pitch", "R_thumb_proximal_yaw",
    "L_pinky_proximal", "L_ring_proximal", "L_middle_proximal",
    "L_index_proximal", "L_thumb_proximal_pitch", "L_thumb_proximal_yaw",
]
RANGES = np.array([[0, 1.7]] * 4 + [[0, .5], [-.1, 1.3]] +
                  [[0, 1.7]] * 4 + [[0, .5], [-.1, 1.3]])

class H1InspireModelTest(unittest.TestCase):
    def test_model_load_mapping_and_motion(self):
        for robot, actuators in (("h1", 32), ("h1_2", 39)):
            with self.subTest(robot=robot):
                path = ROOT / f"unitree_robots/{robot}/scene_inspire_fixed.xml"
                model = mujoco.MjModel.from_xml_path(str(path))
                data = mujoco.MjData(model)
                pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
                self.assertEqual(model.body_parentid[pelvis], 0)
                self.assertEqual(model.body_dofnum[pelvis], 0)
                initial_pelvis = model.body_pos[pelvis].copy()
                for _ in range(1000):
                    mujoco.mj_step(model, data)
                np.testing.assert_allclose(data.xpos[pelvis], initial_pelvis, atol=1e-10)
                self.assertEqual(model.nu, actuators)
                self.assertEqual(model.neq, 12)
                names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                         for i in range(model.nu)]
                self.assertEqual(names[-12:], HANDS)
                np.testing.assert_allclose(model.actuator_ctrlrange[-12:], RANGES)
                hand_ids = np.arange(model.nu - 12, model.nu)
                hand_qadr = np.array([model.jnt_qposadr[model.actuator_trnid[i, 0]]
                                      for i in hand_ids])
                initial = data.qpos[hand_qadr].copy()
                data.ctrl[hand_ids] = RANGES[:, 1]
                for _ in range(2500):
                    mujoco.mj_step(model, data)
                self.assertGreater(float(np.linalg.norm(data.qpos[hand_qadr] - initial)), .1)
                self.assertTrue(np.isfinite(data.qpos).all())
                self.assertEqual(len(set(names)), len(names))
                for side, parent in (("L_hand_base_link", "left_wrist_yaw_link" if robot == "h1_2" else "left_elbow_link_ball_hand"),
                                     ("R_hand_base_link", "right_wrist_yaw_link" if robot == "h1_2" else "right_elbow_link_ball_hand")):
                    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, side)
                    self.assertEqual(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                                       model.body_parentid[bid]), parent)

if __name__ == "__main__":
    unittest.main()
