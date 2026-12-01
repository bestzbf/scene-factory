import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from camera_alignment import parameters, project
from photo_layout_fit import (_box_bounds, _camera_axes, _camera_side_limits, _in_frame_bounds,
                              _local_points, _valid_fixture_point, fit, load_observations, prompt_section)


class PhotoLayoutFitTests(unittest.TestCase):
    def scene(self):
        camera = {"position": [-.25, 2.5, 2.45], "target": [-.1, 7.4, .9],
                  "lens_mm": 23., "roll_degrees": -1.}
        true = parameters(camera) + np.array([.15, -.2, .07, 3., -2., 1.5, 1.])
        objects = [
            {"id": "shelf_a", "category": "shelf",
             "position": [-.65, 4.5, 0.], "dimensions": [.8, .45, 1.75],
             "rotation_z_deg": 90.},
            {"id": "shelf_b", "category": "shelf",
             "position": [.65, 6.5, 0.], "dimensions": [.8, .45, 1.75],
             "rotation_z_deg": 90.},
        ]
        bundle = {
            "scene_id": "synthetic",
            "shared_scene": {
                "base_scene": {"room": {"width": 4.4, "depth": 9., "height": 2.85},
                               "objects": objects, "camera": camera},
                "camera": {"roll_degrees": camera["roll_degrees"]},
            },
            "views": [{"id": "view_01", "width": 1280, "height": 720,
                       "camera": camera}],
        }
        layout = {
            "scene_id": "synthetic",
            "room": {"width": 4.4, "depth": 9., "height": 2.85},
            "architecture": {"front_wall": False, "omit_surfaces": []},
            "objects": objects,
            "views": [{"id": "view_01", "width": 1280, "height": 720,
                       "camera": camera}],
        }
        axes = ("room_width", "room_length", "vertical")
        world_axes = {
            "room_width": np.array([1., 0., 0.]),
            "room_length": np.array([0., 1., 0.]),
            "vertical": np.array([0., 0., 1.]),
        }
        right, up, forward = _camera_axes(true)
        focal = 1280 * true[6] / 36.
        lines = []
        for index, axis in enumerate(axes + axes):
            midpoint = np.array([330. + 135. * index, 130. + 61. * index])
            direction = world_axes[axis]
            vanishing_line = np.array([
                focal * (right @ direction) + (forward @ direction) * (640. - midpoint[0]),
                -focal * (up @ direction) + (forward @ direction) * (360. - midpoint[1]),
            ])
            vanishing_line /= np.linalg.norm(vanishing_line)
            delta = vanishing_line * 100.
            a, b = (midpoint - delta) / [1280., 720.], (midpoint + delta) / [1280., 720.]
            lines.append({"axis": axis, "a": a.tolist(), "b": b.tolist(),
                          "confidence": .98, "evidence": "synthetic room edge"})
        fixtures = []
        for obj in objects:
            box = _box_bounds(obj, true, 1280, 720) / np.tile([1280., 720.], 2)
            truncated = [side for side, coord in zip(("left", "top", "right", "bottom"), box)
                         if not 0 <= coord <= 1]
            fixtures.append({"id": obj["id"], "category": "shelf",
                             "xyxy": box.clip(0, 1).tolist(), "truncated": truncated,
                             "confidence": .98, "evidence": "synthetic fixture"})
        survey = {"views": [{"id": "view_01", "lines": lines, "fixtures": fixtures}]}
        return bundle, layout, survey, camera

    def test_joint_lines_and_shared_layout_boxes_recover_photo_camera(self):
        bundle, layout, survey, initial = self.scene()
        result, report = fit(bundle, layout, survey)
        json.dumps(report, allow_nan=False)
        self.assertIn(report["status"], ("applied", "partial"))
        row = report["views"]["view_01"]
        self.assertIn(row["status"], ("applied", "applied_at_physical_boundary"))
        self.assertLess(row["median_train_candidate_px720"],
                        row["median_train_before_px720"])
        self.assertLess(row["median_holdout_candidate_px720"],
                        row["median_holdout_before_px720"])
        self.assertEqual(result["shared_scene"]["base_scene"]["objects"],
                         bundle["shared_scene"]["base_scene"]["objects"])
        self.assertNotEqual(result["views"][0]["camera"], initial)

    def test_fixture_correspondence_uses_semantics_instead_of_proxy_categories(self):
        import copy
        bundle, layout, survey, _ = self.scene()
        layout["objects"] = copy.deepcopy(layout["objects"])
        for row in bundle["shared_scene"]["base_scene"]["objects"]:
            row["category"] = "box"
        layout["objects"][0]["category"] = "double_sided_peg_shelf"
        measurement = survey["views"][0]["fixtures"][1]
        measurement["id"] = "wrong_shelf_identity"

        result, report = fit(bundle, layout, survey)
        row = report["views"]["view_01"]
        self.assertEqual(row["fixture_correspondences"], [{
            "id": "shelf_a", "category": "double_sided_peg_shelf", "source": "exact_layout_id"}])
        self.assertEqual(row["dropped_fixtures"], [{
            "id": "wrong_shelf_identity", "reason": "id_not_in_effective_scene"}])
        self.assertEqual(row["fixture_count"], 1)
        self.assertEqual(result["shared_scene"]["base_scene"]["objects"],
                         bundle["shared_scene"]["base_scene"]["objects"])

    def test_lines_alone_do_not_claim_fixture_calibration(self):
        bundle, layout, survey, _ = self.scene()
        for row in survey["views"][0]["fixtures"]:
            row["id"] += "_different"
        _, report = fit(bundle, layout, survey)
        self.assertNotEqual(report["status"], "applied")
        view = report["views"]["view_01"]
        self.assertEqual(view["constraint_scope"], "lines_only")
        self.assertEqual(view["fixture_count"], 0)
        self.assertEqual(len(view["dropped_fixtures"]), 2)

    def test_survey_prompt_uses_observed_ids_not_seed_poses(self):
        _, _, survey, _ = self.scene()
        survey["fixture_inventory"] = [{"id": "seed-only-fixture", "xy": [4.123, 5]}]
        section = prompt_section(survey)
        self.assertIn('"id":"shelf_a"', section)
        self.assertIn('entrance_frame_left', section)
        self.assertNotIn('seed-only-fixture', section)
        self.assertNotIn('4.123', section)

    def test_occlusion_constraint_uses_rotated_fixture_footprint(self):
        bundle, _, _, _ = self.scene()
        shelf = bundle["shared_scene"]["base_scene"]["objects"][0]
        lower, upper = np.zeros(3), np.full(3, 9.)
        measurement = {"camera_side_of_fixtures": [
            {"id": shelf["id"], "axis": "room_length", "side": "lower_coordinate"}]}
        report = _camera_side_limits(measurement, {shelf["id"]: shelf}, lower, upper)
        # Y extent of a 90-degree shelf is its local length on X, not its depth.
        self.assertAlmostEqual(upper[1], shelf["position"][1] - shelf["dimensions"][0]/2 - .06)
        self.assertEqual(report[0]["status"], "used")

    def test_fixture_point_is_bound_to_exact_id_and_declared_extent(self):
        row = {"id":"shelf_a", "label":"visible corner", "xy":[.31,.6],
               "local_xyz":[-.5,-.5,.8], "confidence":.96, "holdout":True}
        self.assertTrue(_valid_fixture_point(row, {"shelf_a"}))
        self.assertFalse(_valid_fixture_point(row, {"shelf_b"}))
        self.assertFalse(_valid_fixture_point({**row, "local_xyz":[-.6,-.5,.8]}, {"shelf_a"}))

    def test_in_frame_bounds_do_not_count_the_part_below_the_photo(self):
        silhouette = [(0, 40), (16, 20), (150, 160), (130, 180)]
        clipped = _in_frame_bounds(silhouette, 120, 80)
        np.testing.assert_allclose(clipped, [0, 20, 16 + (80-20)*(150-16)/(160-20), 80])
        self.assertIsNone(_in_frame_bounds([(90, 71), (110, 90), (130, 110)], 100, 70))

    def test_held_fixture_corner_and_edge_only_change_validation_errors(self):
        from copy import deepcopy
        bundle, layout, survey, initial = self.scene()
        measurement = survey["views"][0]
        observed = measurement["fixtures"][0]
        observed["holdout_sides"] = ["right"]
        obj = bundle["shared_scene"]["base_scene"]["objects"][0]
        local = [-.5, -.5, .9]
        xy, _ = project([_local_points(obj, np.array(local))], parameters(initial), 1280, 720)
        measurement["fixture_points"] = [{
            "id": obj["id"], "label": "withheld upright", "xy": (xy[0] / [1280, 720]).tolist(),
            "local_xyz": local, "confidence": .95, "holdout": True,
        }]
        changed = deepcopy(survey)
        changed["views"][0]["fixtures"][0]["xyxy"][2] += .13
        changed["views"][0]["fixture_points"][0]["xy"][0] += .20
        _, original_report = fit(bundle, layout, survey)
        _, changed_report = fit(bundle, layout, changed)
        before, after = [r["views"]["view_01"]["measurements"] for r in (original_report, changed_report)]
        self.assertEqual([r for r in before if not r["holdout"]], [r for r in after if not r["holdout"]])
        changed_ids = {a["id"] for a,b in zip(before, after) if a["candidate"] != b["candidate"]}
        self.assertEqual(changed_ids, {"shelf_a:right", "shelf_a:withheld upright:x"})

    def test_held_only_view_produces_finite_rejection_diagnostics(self):
        bundle, layout, survey, _ = self.scene()
        survey["views"][0]["fixtures"] = []
        for line in survey["views"][0]["lines"]:
            line["holdout"] = True
        unchanged, report = fit(bundle, layout, survey)
        self.assertEqual(unchanged, bundle)
        self.assertEqual(report["views"]["view_01"]["reason"], "no_training_photo_measurements")
        json.dumps(report, allow_nan=False)

    def test_observations_are_bound_to_exact_ordered_photos(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo = root / "photo.jpg"
            photo.write_bytes(b"source-photo")
            import hashlib
            survey = {
                "schema_version": 1,
                "scene_id": "shop",
                "source_sha256": {
                    "view_01": hashlib.sha256(photo.read_bytes()).hexdigest(),
                },
                "views": [{"id": "view_01", "lines": [], "fixtures": []}],
            }
            path = root / "shop.json"
            path.write_text(json.dumps(survey), encoding="utf-8")
            loaded, record = load_observations(
                path, "shop", [{"sha256": survey["source_sha256"]["view_01"]}])
            self.assertEqual(loaded["scene_id"], "shop")
            self.assertEqual(record["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                load_observations(path, "shop", [{"sha256": "0" * 64}])


if __name__ == "__main__":
    unittest.main()
