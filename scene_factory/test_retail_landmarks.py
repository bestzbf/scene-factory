import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from batch import file_sha256
from camera_alignment import parameters, project
from retail_landmarks import _basis, _corrected_wall_coolers, _rot, fit, load_survey


def fixture():
    def camera(x, y, aim):
        return {"position": [x, y, 2.68], "target": aim, "lens_mm": 19.5, "roll_degrees": 1.}

    poses = [camera(-1.9, 7.85, [-.4, 2.2, .65]), camera(-.55, 6.9, [.3, 1.4, .85]),
             camera(1.5, 8.3, [.2, 2.4, .65]), camera(1.86, 6.6, [.4, 1.5, .72])]
    views = [{"id": f"view_{i:02d}", "width": 720, "height": 576, "camera": c}
             for i, c in enumerate(poses, 1)]
    objects = [
        {"id": "fixture_left", "dimensions": [2.2, .64, 1.67], "position": [-.95, 3.7, 0.],
         "rotation_z_deg": 0.},
        {"id": "fixture_right", "dimensions": [1.88, .81, 1.95], "position": [1.17, 2.83, 0.],
         "rotation_z_deg": -7.},
    ]
    layout = {"architecture": {"front_wall": False, "omit_surfaces": []},
              "room": {"width": 6., "depth": 9., "height": 3.2}, "views": copy.deepcopy(views),
              "objects": [{"id": o["id"], "xy": o["position"][:2], "rotation_z_deg": o["rotation_z_deg"],
                           "support_id": "floor", "category": c}
                          for o, c in zip(objects, ("shelf", "glass_door_refrigerator"))]}
    targets = {"door": {"object_id": "front_opening", "face": "interior"},
               "shelf": {"object_id": "fixture_left", "face": "back"},
               "cooler": {"object_id": "fixture_right", "face": "back"}}
    assemblies = []
    for aid, kind in (("door", "door_frame"), ("shelf", "shelf_end"), ("cooler", "cooler")):
        points = []
        for where, f in (("left", 0.), ("mid", .5), ("right", 1.)):
            for top in (True, False):
                if aid == "door":
                    world = [.12 + 1.95 * (.5 - f), .055, 2.18 if top else .05]
                else:
                    obj = objects[aid == "cooler"]
                    pt = _basis("back", obj["dimensions"], f, top)
                    world = np.array(obj["position"]) + np.r_[_rot(pt[:2], obj["rotation_z_deg"]), pt[2]]
                obs = []
                for v in views:
                    xy, depth = project([world], parameters(v["camera"]), 720, 576)
                    point = xy[0] / [720, 576]
                    if min(point) > 0 and max(point) < 1 and depth[0] > 0:
                        obs.append({"view_id": v["id"], "xy": point.tolist(), "confidence": .97})
                if len(obs) >= 2:
                    points.append({"role": where + ("_top" if top else "_bottom"), "observations": obs})
        assemblies.append({"id": aid, "kind": kind, "points": points})
    for v in layout["views"]:
        v["camera"]["position"][0] += .31
        v["camera"]["target"][1] += .8
        v["camera"]["target"][2] += .31
    layout["objects"][0]["xy"] = [-1.27, 4.02]
    layout["objects"][1]["xy"] = [1.4, 2.58]
    base = copy.deepcopy(objects)
    for entry, request in zip(base, layout["objects"]):
        entry["position"][:2] = request["xy"]
    bundle = {"views": copy.deepcopy(layout["views"]), "shared_scene": {"base_scene": {"objects": base}}}
    return bundle, layout, {"assemblies": assemblies, "targets": targets}


class LandmarkTests(unittest.TestCase):
    def test_shared_fit_reduces_unused_photo_point_errors_and_moves_layout(self):
        bundle, layout, survey = fixture()
        updated, report = fit(bundle, layout, survey)
        self.assertIsNotNone(updated, report.get("reason"))
        self.assertGreaterEqual(report["holdout_observations"], 3)
        self.assertLess(report["holdout_candidate_px"], report["holdout_before_px"] * .6)
        for row in report["per_view"].values():
            self.assertLess(row["median_candidate_px"], row["median_before_px"])
        self.assertNotEqual(updated["objects"][0]["xy"], layout["objects"][0]["xy"])
        self.assertEqual(updated["objects"][0]["support_id"], layout["objects"][0]["support_id"])
        self.assertEqual(len(updated["retail_details"]["structures"]), 3)

    def test_sparse_photos_do_not_move_any_camera_or_object(self):
        bundle, layout, survey = fixture()
        original = copy.deepcopy(layout)
        survey["targets"] = {"door": survey["targets"]["door"]}
        candidate, report = fit(bundle, layout, survey)
        self.assertIsNone(candidate)
        self.assertEqual(report["reason"], "insufficient_shared_landmarks")
        self.assertEqual(layout, original)

    def test_flips_only_a_verified_glass_face_against_a_retained_wall(self):
        bundle, layout, survey = fixture()
        survey["targets"] = {"cooler": {"object_id": "fixture_right", "face": "front"}}
        fridge = bundle["shared_scene"]["base_scene"]["objects"][1]
        fridge["position"][0] = 2.50
        fridge["rotation_z_deg"] = 90.
        layout["objects"][1]["rotation_z_deg"] = 90.
        selection = {"objects": {fridge["id"]: {"geometry_source": "shared_parametric_builder"}}}
        moves = _corrected_wall_coolers(bundle, layout, selection, survey)
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0]["yaw_after_degrees"], -90)
        selection["objects"][fridge["id"]]["geometry_source"] = "external_catalog_glb"
        self.assertEqual(_corrected_wall_coolers(bundle, layout, selection, survey), [])

    def test_refuses_a_reordered_or_replaced_reference_photo(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "survey.json"
            doc = {"schema_version": 1, "scene_id": "test_shop", "source_sha256": {"view_01": "a"},
                   "assemblies": [], "targets": {}}
            path.write_text(json.dumps(doc))
            self.assertEqual(load_survey(path, "test_shop", [{"sha256": "a"}])[1]["sha256"], file_sha256(path))
            with self.assertRaisesRegex(ValueError, "photo hashes differ"):
                load_survey(path, "test_shop", [{"sha256": "b"}])


if __name__ == "__main__":
    unittest.main()
