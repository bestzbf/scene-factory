"""Jointly fit asset poses and cameras to shared physical photo landmarks."""

import copy
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from batch import file_sha256, read_json
from camera_alignment import parameters, project
from multiview_spec import SAFE_ID

FACES = {"front", "back", "left_end", "right_end"}
KINDS = {
    "cooler": {"glass_door_refrigerator", "open_display_refrigerator", "refrigerator"},
    "shelf_end": {"shelf", "display_rack", "wire_display_rack", "countertop_display_rack"},
}
HORIZONTAL = {"left": 0., "right": 1., "mid": .5, "quarter": .25, "three_quarter": .75}


def load_survey(path, scene_id, sources):
    """Only use observations measured on these exact ordered source photos."""
    path = Path(path).resolve()
    if path.stat().st_size > 200_000:
        raise ValueError("Landmark survey exceeds 200 KB")
    digest = file_sha256(path)
    survey = read_json(path)
    keys = {"schema_version", "scene_id", "source_sha256", "assemblies", "targets"}
    if set(survey) != keys or survey["schema_version"] != 1 or survey["scene_id"] != scene_id:
        raise ValueError("Landmark survey requires a bound version-1 survey for this group")
    expected = {f"view_{index:02d}": s["sha256"] for index, s in enumerate(sources, 1)}
    if survey["source_sha256"] != expected or file_sha256(path) != digest:
        raise ValueError("Landmark survey photo hashes differ from the batch")
    return survey, {"path": str(path), "sha256": digest}


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _read_tracks(survey, layout):
    from photo_geometry_alignment import _room_side

    views = {v["id"]: v for v in layout["views"]}
    room = layout["room"]
    front_open = not layout["architecture"]["front_wall"] or "front" in layout["architecture"]["omit_surfaces"]
    entries = {o["id"]: o for o in layout["objects"]}
    targets, occupied = {}, set()
    rows = []
    assemblies = survey["assemblies"]
    if not isinstance(assemblies, list) or len(assemblies) > 12 or not isinstance(survey["targets"], dict):
        raise ValueError("Invalid landmark assembly count or target bindings")
    by_id = {}
    for assembly in assemblies:
        if not isinstance(assembly, dict) or not isinstance(assembly.get("id"), str):
            raise ValueError("Invalid landmark assembly ID")
        identifier = assembly["id"]
        if not SAFE_ID.fullmatch(identifier) or identifier in by_id:
            raise ValueError("Invalid or repeated landmark assembly ID")
        by_id[identifier] = assembly
    if not set(survey["targets"]) <= set(by_id):
        raise ValueError("Landmark target has no measured assembly")
    for identifier, mapping in sorted(survey["targets"].items()):
        assembly = by_id[identifier]
        kind = assembly.get("kind")
        if not isinstance(mapping, dict) or set(mapping) != {"object_id", "face"}:
            raise ValueError("Landmark targets require object_id and face")
        object_id, face = mapping["object_id"], mapping["face"]
        if not isinstance(object_id, str) or not isinstance(face, str):
            raise ValueError("Invalid landmark target")
        if kind == "door_frame":
            if object_id != "front_opening" or face != "interior" or not front_open:
                continue
        elif (kind not in KINDS or face not in FACES or object_id not in entries
              or entries[object_id]["category"] not in KINDS[kind]
              or entries[object_id]["support_id"] != "floor"):
            continue
        if object_id in occupied:
            raise ValueError("A landmark target may be bound only once")
        occupied.add(object_id)
        targets[identifier] = (object_id, face, kind)
        points = assembly.get("points")
        if not isinstance(points, list) or not 2 <= len(points) <= 10:
            raise ValueError("A landmark assembly requires 2..10 physical points")
        seen_roles = set()
        for point in points:
            role = point["role"]
            horizontal, separator, vertical = role.rpartition("_")
            if (not separator or horizontal not in HORIZONTAL or vertical not in {"top", "bottom"}
                    or role in seen_roles):
                raise ValueError("Invalid or repeated physical landmark role")
            seen_roles.add(role)
            seen_views, track = set(), []
            if not 2 <= len(point["observations"]) <= len(views):
                raise ValueError("A landmark track requires 2 or more views")
            for obs in point["observations"]:
                vid, xy, confidence = obs["view_id"], obs["xy"], obs["confidence"]
                if (vid not in views or vid in seen_views or not isinstance(xy, list) or len(xy) != 2
                        or not all(_finite(v) and 0 <= v <= 1 for v in [*xy, confidence])):
                    raise ValueError("Invalid or duplicate physical landmark observation")
                seen_views.add(vid)
                if confidence < .7 or _room_side(views[vid]["camera"]["position"], room, front_open) is None:
                    continue
                track.append((vid, identifier, role, tuple(xy), confidence))
            if len(track) >= 2:
                rows.extend(sorted(track))
    return sorted(rows), targets, views, front_open


def _basis(face, dimensions, fraction, top):
    width, depth, height = dimensions
    f = fraction - .5
    xy = {"front": (f * width, -depth / 2), "back": (-f * width, depth / 2),
          "left_end": (-width / 2, -f * depth), "right_end": (width / 2, f * depth)}[face]
    return np.r_[xy, height * (.96 if top else .055)]


def _door_in_layout(layout):
    parts = {p["id"]: p for p in layout.get("retail_details", {}).get("structures", [])}
    left, right, head = (parts.get("landmark_entrance_" + k) for k in ("left", "right", "header"))
    if left and right and head:
        return np.array([head["center_m"][0], left["center_m"][0] - right["center_m"][0] - left["size_m"][0],
                         head["center_m"][2] - head["size_m"][2] / 2])
    return None


def _camera_from(values, old):
    yaw, pitch = np.radians(values[3:5])
    aim = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
    dist = np.linalg.norm(np.subtract(old["target"], old["position"]))
    return {"position": values[:3].round(7).tolist(), "target": (values[:3] + aim * dist).round(7).tolist(),
            "roll_degrees": round(float(values[5]), 7), "lens_mm": round(float(values[6]), 7)}


def _norm_yaw(angle):
    return (angle + 180.) % 360. - 180.


def _rot(xy, angle):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def _move_family(layout, object_id, center, angle):
    entries = {obj["id"]: obj for obj in layout["objects"]}
    origin = np.asarray(entries[object_id]["xy"])
    delta = _norm_yaw(angle - entries[object_id]["rotation_z_deg"])
    group = {object_id}
    while True:
        expanded = group | {item["id"] for item in entries.values() if item["support_id"] in group}
        if expanded == group:
            break
        group = expanded
    for identifier in sorted(group):
        obj = entries[identifier]
        obj["xy"] = (np.asarray(center) + _rot(np.asarray(obj["xy"]) - origin, delta)).round(7).tolist()
        obj["rotation_z_deg"] = round(_norm_yaw(obj["rotation_z_deg"] + delta), 7)


def _corrected_wall_coolers(bundle, layout, selection, survey):
    """A verified glass-front builder must not put its display face against a retained wall."""
    observations, targets, _, _ = _read_tracks(survey, layout)
    measured_ids = {row[1] for row in observations}
    entries = {o["id"]: o for o in bundle["shared_scene"]["base_scene"]["objects"]}
    requests = {o["id"]: o for o in layout["objects"]}
    room = layout["room"]
    omitted = set(layout["architecture"]["omit_surfaces"])
    changes = []
    for assembly, (identifier, face, kind) in targets.items():
        if kind != "cooler" or face != "front" or assembly not in measured_ids:
            continue
        row = selection["objects"].get(identifier, {})
        if row.get("geometry_source") != "shared_parametric_builder":
            continue
        entry = entries[identifier]
        w, d, _ = entry["dimensions"]
        if w < 1.8 * d:
            continue
        front = _rot([0, -1], entry["rotation_z_deg"])
        x, y = entry["position"][:2]
        walls = [("left", [-1, 0], x+room["width"]/2), ("right", [1, 0], room["width"]/2-x),
                 ("back", [0, 1], room["depth"]-y)]
        for wall, normal, distance in walls:
            # At this angle the front contracts most of the distance to the wall.
            clear = distance - (d/2) * abs(np.dot(front, normal)) - (w/2) * abs(np.dot(_rot([1, 0], entry["rotation_z_deg"]), normal))
            if wall in omitted or np.dot(front, normal) < .995 or not -.015 <= clear <= .22:
                continue
            requested_angle = requests[identifier]["rotation_z_deg"]
            changes.append({"object_id": identifier, "wall": wall, "glass_clearance_before_m": round(float(clear), 4),
                            "yaw_before_degrees": requested_angle, "yaw_after_degrees": _norm_yaw(requested_angle+180)})
            break
    return changes


def _measure(bundle, door, rows, targets):
    entries = {o["id"]: o for o in bundle["shared_scene"]["base_scene"]["objects"]}
    views = {v["id"]: v for v in bundle["views"]}
    xy, depth = [], []
    for vid, aid, role, _, _ in rows:
        object_id, face, kind = targets[aid]
        horizontal, vertical = role.rsplit("_", 1)
        fraction, top = HORIZONTAL[horizontal], vertical == "top"
        if kind == "door_frame":
            point = [door[0] + door[1] * (.5 - fraction), .055, door[2] if top else .05]
        else:
            obj = entries[object_id]
            local = _basis(face, obj["dimensions"], fraction, top)
            point = np.asarray(obj["position"]) + np.r_[_rot(local[:2], obj["rotation_z_deg"]), local[2]]
        view = views[vid]
        pixels, distances = project([point], parameters(view["camera"]), view["width"], view["height"])
        xy.append(pixels[0])
        depth.append(distances[0])
    return np.array(xy), np.array(depth)


def _split(rows):
    """Leave independent image observations out while keeping each shared track fitted."""
    by_track = {}
    for index, (vid, aid, role, _, _) in enumerate(rows):
        by_track.setdefault((aid, role), []).append((index, vid))
    remaining = {vid: sum(row[0] == vid for row in rows) for vid in {r[0] for r in rows}}
    held = []
    for _, observations in sorted(by_track.items()):
        if len(observations) < 3:
            continue
        index, vid = max(observations, key=lambda value: (remaining[value[1]], value[1]))
        if remaining[vid] > 5:
            held.append(index)
            remaining[vid] -= 1
    return np.array(sorted(set(range(len(rows))) - set(held))), np.array(sorted(held), dtype=int)


def fit(bundle, layout, survey):
    """Return a candidate semantic layout and measured diagnostics, or a rejection."""
    from photo_geometry_alignment import _room_side

    rows, targets, views, front_open = _read_tracks(survey, layout)
    camera_ids = sorted({v for v, *_ in rows})
    active = {v for v in camera_ids if sum(row[0] == v for row in rows) >= 5
              and len({row[1] for row in rows if row[0] == v}) >= 2}
    use = [r for r in rows if r[0] in active]
    connected = {}
    for vid, aid, role, *_ in use:
        connected.setdefault((aid, role), set()).add(vid)
    shared = {key for key, ids in connected.items() if len(ids) >= 2}
    use = [r for r in use if r[1:3] in shared]
    usable_groups = {aid for aid, _ in shared}
    report = {"status": "rejected", "observations": len(rows), "fit_observations": len(use),
              "fit_views": sorted(active), "unfitted_views": sorted(set(views) - active),
              "assemblies": {aid: {"object_id": obj, "face": face, "kind": kind}
                              for aid, (obj, face, kind) in targets.items()},
              "eligible_points_by_view": {vid: sum(row[0] == vid for row in rows) for vid in sorted(views)},
              "metric_scale_measured": False}
    if (len(active) < 2 or len(usable_groups) < 2 or len(use) < 12
            or any(sum(r[0] == vid for r in use) < 4 for vid in active)):
        return None, dict(report, reason="insufficient_shared_landmarks")
    linked = {min(active)}
    while True:
        expanded = linked | {vid for key in shared if linked & connected[key] for vid in connected[key]}
        if linked == expanded:
            break
        linked = expanded
    if linked != active:
        return None, dict(report, reason="disconnected_landmark_views")
    training, holdout = _split(use)
    report["holdout_observations"] = len(holdout)
    if len(holdout) < 3:
        return None, dict(report, reason="insufficient_held_out_observations")
    effective = {v["id"]: v for v in bundle["views"]}
    entries = {o["id"]: o for o in bundle["shared_scene"]["base_scene"]["objects"]}
    room = layout["room"]
    default_door = _door_in_layout(layout)
    if default_door is None:
        default_door = np.array([0., min(2.0, room["width"] * .55), min(2.12, room["height"] - .2)])
    rows_by_view = {vid: np.array([i for i, r in enumerate(use) if r[0] == vid]) for vid in active}
    targets_px = np.array([np.multiply(xy, [views[v]["width"], views[v]["height"]])
                           for v, _, _, xy, _ in use])
    edge = np.array([max(views[v]["width"], views[v]["height"]) for v, *_ in use])
    weights = np.sqrt([row[-1] for row in use]) * 720. / edge
    blocks, initial, lower, upper, priors = {}, [], [], [], []

    def add(key, values, low, high, prior):
        blocks[key] = slice(len(initial), len(initial) + len(values))
        initial.extend(values)
        lower.extend(low)
        upper.extend(high)
        priors.extend(prior)

    for vid in sorted(active):
        p = parameters(effective[vid]["camera"])
        side = _room_side(p[:3], room, front_open)
        lower_cam = np.maximum(p - [1.6, 2.4, .55, 65, 38, 25, 9],
                               [-room["width"]/2+.07, .06 if side == "inside" else -6., .5,
                                -np.inf, -15, -68, max(12, p[6] * .69)])
        upper_cam = np.minimum(p + [1.6, 2.4, .55, 65, 38, 25, 9],
                               [room["width"]/2-.07, room["depth"]-.07 if side == "inside" else -.025,
                                room["height"]-.06, np.inf, 86, 68, min(85, p[6] * 1.42)])
        if np.any(lower_cam >= upper_cam) or np.any(p < lower_cam) or np.any(p > upper_cam):
            return None, dict(report, reason="initial_camera_outside_fit_bounds", conflicting_view=vid)
        add(vid, p, lower_cam, upper_cam, [.55, .75, .27, 21., 16., 9., 4.])
    for aid in sorted(usable_groups):
        object_id, face, kind = targets[aid]
        if kind == "door_frame":
            low = [-room["width"]*.35, .8, 1.7]
            high = [room["width"]*.35, min(4., room["width"]-.20), min(2.9, room["height"]-.12)]
            values = np.clip(default_door, low, high)
            add(aid, values, low, high, [.66, .55, .25])
        else:
            entry = entries[object_id]
            p = np.r_[entry["position"][:2], entry["rotation_z_deg"]]
            add(aid, p, p - [.43, .55, 16.], p + [.43, .55, 16.], [.19, .25, 7.])
    initial, lower, upper, priors = map(np.asarray, (initial, lower, upper, priors))
    if np.any(upper - lower < 1.e-6):
        return None, dict(report, reason="insufficient_physical_clearance")
    bases = {}
    for index, (vid, aid, role, *_) in enumerate(use):
        object_id, face, kind = targets[aid]
        horizontal, vertical = role.rsplit("_", 1)
        f = HORIZONTAL[horizontal]
        if kind == "door_frame":
            bases[index] = (.5 - f, vertical == "top")
        else:
            entry = entries[object_id]
            local = _basis(face, entry["dimensions"], f, vertical == "top")
            bases[index] = np.r_[local[:2], local[2] + entry["position"][2]]

    def projected(p):
        world = []
        for i, (_, aid, _, _, _) in enumerate(use):
            item = p[blocks[aid]]
            local = bases[i]
            if targets[aid][2] == "door_frame":
                world.append([item[0] + item[1] * local[0], .055, item[2] if local[1] else .05])
            else:
                world.append(np.r_[item[:2] + _rot(local[:2], item[2]), local[2]])
        world = np.asarray(world)
        pixels, depth = np.empty((len(use), 2)), np.empty(len(use))
        for vid, indices in rows_by_view.items():
            view = views[vid]
            pixels[indices], depth[indices] = project(world[indices], p[blocks[vid]], view["width"], view["height"])
        return pixels, depth

    sparsity = np.zeros((len(training) * 3 + len(initial), len(initial)), dtype=bool)
    for i, idx in enumerate(training):
        vid, aid = use[idx][:2]
        for key in (vid, aid):
            sparsity[2*i:2*i+2, blocks[key]] = True
            sparsity[2*len(training)+i, blocks[key]] = True
    sparsity[-len(initial):] = np.eye(len(initial), dtype=bool)

    def residual(p):
        px, depth = projected(p)
        errors = (px[training] - targets_px[training]) * weights[training, None]
        return np.r_[errors.ravel(), 350. * np.minimum(depth[training] - .15, 0),
                     7.5 * (p - initial) / priors]

    result = least_squares(residual, np.clip(initial, lower+1.e-7, upper-1.e-7),
                           bounds=(lower, upper), jac_sparsity=sparsity, x_scale=priors,
                           loss="soft_l1", f_scale=12., max_nfev=170)
    before_px, _ = projected(initial)
    after_px, distances = projected(result.x)

    def errors(px):
        return np.linalg.norm(px - targets_px, axis=1) * 720. / edge

    before, after = errors(before_px), errors(after_px)
    report.update(solver_converged=bool(result.success), residual_units="pixels at 720px long edge",
                  median_before_px=round(float(np.median(before)), 2),
                  median_candidate_px=round(float(np.median(after)), 2),
                  p90_candidate_px=round(float(np.percentile(after, 90)), 2),
                  holdout_before_px=round(float(np.median(before[holdout])), 2),
                  holdout_candidate_px=round(float(np.median(after[holdout])), 2))
    report["per_view"] = {vid: {"n": len(idx), "median_before_px": round(float(np.median(before[idx])), 2),
                                "median_candidate_px": round(float(np.median(after[idx])), 2)}
                          for vid, idx in sorted(rows_by_view.items())}
    held = set(holdout.tolist())
    report["points"] = [{"view_id": v, "assembly": a, "role": r, "observed_xy": list(xy),
                         "before_xy": (before_px[i] / [views[v]["width"], views[v]["height"]]).round(6).tolist(),
                         "candidate_xy": (after_px[i] / [views[v]["width"], views[v]["height"]]).round(6).tolist(),
                         "holdout": i in held} for i, (v, a, r, xy, _) in enumerate(use)]
    if (not result.success or not np.isfinite(after).all() or min(distances) <= .10
            or np.median(after) > min(30., .83 * np.median(before))
            or np.percentile(after, 90) > 58.
            or np.median(after[holdout]) > min(42., .9 * np.median(before[holdout]))
            or any(np.median(after[idx]) > np.median(before[idx]) + 5 for idx in rows_by_view.values())):
        return None, dict(report, reason="landmark_reprojection_gate")
    candidate = copy.deepcopy(layout)
    for view in candidate["views"]:
        if view["id"] in active:
            view["camera"] = _camera_from(result.x[blocks[view["id"]]], effective[view["id"]]["camera"])
    for aid in sorted(usable_groups):
        object_id, _, kind = targets[aid]
        values = result.x[blocks[aid]]
        if kind == "door_frame":
            x, width, height = values
            if abs(x) + width/2 + .045 > room["width"]/2:
                return None, dict(report, reason="door_frame_outside_room")
            detail = candidate.setdefault("retail_details", {"structures": [], "fixtures": [], "floor_tiles": []})
            detail["structures"] = [p for p in detail["structures"] if not p["id"].startswith("landmark_entrance_")]
            for part, centre, size in (
                ("left", [x + width/2 + .025, .055, height/2], [.05, .055, height]),
                ("right", [x - width/2 - .025, .055, height/2], [.05, .055, height]),
                ("header", [x, .055, height+.025], [width+.10, .055, .05]),
            ):
                detail["structures"].append({"id": "landmark_entrance_" + part, "role": "door_frame",
                    "center_m": [round(float(v), 7) for v in centre], "size_m": [round(float(v), 7) for v in size],
                    "rotation_z_deg": 0, "color": [.45, .46, .46]})
            continue
        _move_family(candidate, object_id, values[:2], values[2])
    report["status"] = "candidate"
    return candidate, report


def select_with_landmarks(base, layout, catalog, options, survey, **selection_kwargs):
    """Share the same collision-checked calibration path in production and replay."""
    from library_layout import expand_response
    from library_selection import LibrarySelectionError, select_and_place
    from photo_geometry_alignment import _inside_fixture

    bundle, bindings, selection = select_and_place(base, layout, catalog, options=options,
                                                   **selection_kwargs)
    if survey is None:
        return bundle, bindings, selection, layout, None

    def reselect(semantic):
        provisional = expand_response(semantic)
        for view, trusted in zip(provisional["views"], bundle["views"]):
            view["source_image"] = trusted["source_image"]
        return select_and_place(provisional, semantic, catalog, options=options, **selection_kwargs)

    def fallback(report):
        flips = _corrected_wall_coolers(bundle, layout, selection, survey)
        if flips:
            safer = copy.deepcopy(layout)
            entries = {e["id"]: e for e in safer["objects"]}
            for item in flips:
                identifier = item["object_id"]
                _move_family(safer, identifier, entries[identifier]["xy"], item["yaw_after_degrees"])
            try:
                corrected, bound, chosen = reselect(safer)
            except (LibrarySelectionError, ValueError):
                report["layout_only_rejected"] = "placement_validation_failed"
            else:
                return corrected, bound, chosen, safer, dict(report, status="layout_only",
                    layout_only_corrections=flips, fit_views_applied=[])
        return bundle, bindings, selection, layout, report

    candidate, report = fit(bundle, layout, survey)
    if candidate is None:
        return fallback(report)

    def reject(reason):
        return fallback(dict(report, status="rejected", reason=reason))

    try:
        new_bundle, new_bindings, new_selection = reselect(candidate)
    except (LibrarySelectionError, ValueError) as exc:
        if isinstance(exc, LibrarySelectionError):
            report["asset_selection_errors"] = exc.report.get("errors", [])[:8]
        return reject("candidate_failed_asset_or_geometry_validation")

    rows, targets, views, _ = _read_tracks(survey, candidate)
    subset = {(p["view_id"], p["assembly"], p["role"]) for p in report["points"]}
    rows = [row for row in rows if row[:3] in subset]
    door = _door_in_layout(candidate)
    xy, depth = _measure(new_bundle, door, rows, targets)
    actual = {}
    for row, px in zip(rows, xy):
        vid, aid, role, observed, _ = row
        dims = [views[vid]["width"], views[vid]["height"]]
        actual[vid, aid, role] = (px / dims, np.linalg.norm(px - np.multiply(observed, dims)) * 720 / max(dims))
    err, held = [], []
    for point in report["points"]:
        measurement, error = actual[point["view_id"], point["assembly"], point["role"]]
        point["selected_xy"] = measurement.round(6).tolist()
        err.append(error)
        if point["holdout"]:
            held.append(error)
    report["median_selected_px"] = round(float(np.median(err)), 2)
    report["holdout_selected_px"] = round(float(np.median(held)), 2)
    if (min(depth) <= .1 or np.median(err) > min(33., report["median_candidate_px"] + 5)
            or np.percentile(err, 90) > 60.
            or np.median(held) > min(44., report["holdout_candidate_px"] + 5,
                                     .94 * report["holdout_before_px"])):
        return reject("asset_placement_changed_landmark_fit")
    objects = new_bundle["shared_scene"]["base_scene"]["objects"]
    if any(_inside_fixture(v["camera"]["position"], objects)
           for v in new_bundle["views"] if v["id"] in report["fit_views"]):
        return reject("candidate_camera_inside_asset")
    return new_bundle, new_bindings, new_selection, candidate, dict(
        report, status="applied", fit_views_applied=report["fit_views"])
