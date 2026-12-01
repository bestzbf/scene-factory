"""Small, physical appearance replacements for photo-observed retail fixtures."""

import math
import random

import bpy

from retail_refinement import _materials, _unit, stable_seed
from retail_stock_geometry import Mesh
from generate_scene import material


def _loaf(mesh, x, y, bottom, sx, sy, height, crust):
    rings = []
    for z, radius in ((0., .65), (.27, 1.), (.68, .89), (.92, .55), (1., .19)):
        rings.append([(x+sx*radius*math.cos(i*math.tau/12),
                       y+sy*radius*math.sin(i*math.tau/12), bottom+height*z) for i in range(12)])
    for a, b in zip(rings, rings[1:]):
        for i in range(12):
            j = (i+1) % 12
            mesh.face((a[i], a[j], b[j], b[i]), crust)
    mesh.face(rings[-1], crust)
    mesh.face(rings[0][::-1], crust)
    mesh.products += 1


def replace_shaped_fixture(root, spec, atlas, scene_id):
    width, depth, height = spec["dimensions_m"]
    for child in list(root.children_recursive):
        bpy.data.objects.remove(child, do_unlink=True)
    root.scale = (1, 1, 1)
    root.location = spec["position"]
    root.rotation_euler = (0, 0, math.radians(spec["rotation_z_deg"]))
    mesh = Mesh("PhotoObserved_" + root.name)
    mats = _materials(atlas)
    rng = random.Random(stable_seed(scene_id, root.name, 71))
    if spec["mode"] == "chest":
        body = material("PhotoChestFreezerBody", (.72, .77, .75), .33, .18)
        rim = material("PhotoChestFreezerRim", (.84, .87, .84), .28, .25)
        inner = material("PhotoChestFreezerInterior", (.28, .34, .34), .52)
        glass = material("PhotoChestFreezerGlass", (.73, .88, .88), .08)
        shader = next(n for n in glass.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        shader.inputs["Transmission Weight"].default_value = .88
        shader.inputs["IOR"].default_value = 1.45
        top = height - .026
        mesh.box((0, 0, .09), (width, depth, .18), body)
        mesh.box((0, 0, height*.46), (width-.10, depth-.10, .035), inner)
        for sign in (-1, 1):
            mesh.box((0,sign*(depth/2-.028),top/2+.05),(width,.056,top-.10),body)
            mesh.box((sign*(width/2-.028),0,top/2+.05),(.056,depth,top-.10),body)
            mesh.box((0,sign*(depth/2-.036),top),(width,.073,.046),rim)
            mesh.box((sign*(width/2-.035),0,top),(.069,depth,.046),rim)
            mesh.box((sign*(width/4-.014),0,top-.011),(width/2-.079,depth-.134,.009),glass)
            mesh.box((sign*.085,0,top+.012),(.024,depth*.23,.018),rim)
        grid = material("PhotoFreezerBasket", (.63,.66,.64), .45, .28)
        for divider in range(1,4):
            x = width*(divider/4-.5)
            mesh.box((x,0,height*.66),(.008,depth-.14,.012),grid)
            for row in range(1,7):
                y = (depth-.14)*(row/7-.5)
                mesh.box((x,y,height*.57),(.006,.006,height*.20),grid)
        columns = max(3, int((width-.18)/.11))
        spacing = (width-.18)/columns
        for j in range(3):
            y = (depth-.16)*((j+.5)/3-.5)
            for i in range(columns):
                if rng.random() < .13:
                    continue
                x = -width/2+.09+(i+.5)*spacing
                z = height*.50 + rng.random()*.045
                _unit(mesh, [x-spacing*.43,y-.045,z],[x+spacing*.43,y+.045,z+.085],
                      'mixed', rng, mats)
        representation = "photo_observed_glass_lid_chest"
    elif spec["mode"] == "bakery":
        body = material("PhotoBakeryCreamFrame", (.65,.49,.31), .45, .08)
        tray = material("PhotoBakeryTray", (.23,.15,.087), .52)
        strip = material("PhotoBakeryWarmStrip", (1.,.63,.26), .28, emission=1.0)
        crust = [material("PhotoBakeryCrust"+str(i), col, .62)
                 for i,col in enumerate(((.43,.19,.06),(.61,.31,.095),(.71,.43,.16),(.32,.11,.034)))]
        mesh.box((0,0,.117),(width,depth,.234),body)
        mesh.box((0,depth/2-.023,height/2),(width,.046,height),body)
        for x in (-width/2+.018, width/2-.018):
            mesh.box((x,0,height/2),(.036,depth,height),body)
        for tier in range(4):
            z = .28 + (height-.43)*tier/4
            mesh.box((0,0,z),(width-.082,depth-.045,.035),tray)
            mesh.box((0,-depth/2+.028,z+.022),(width-.088,.018,.036),body)
            if tier:
                mesh.box((0,-depth/2+.074,z-.029),(width-.12,.014,.010),strip)
            for row in range(2):
                y = (row-.5)*(depth-.12)/2
                columns = max(2, int((width-.10)/.115))
                pitch = (width-.10)/columns
                for i in range(columns):
                    if rng.random() < .22:
                        continue
                    x = -width/2+.05+(i+.5)*pitch
                    _loaf(mesh,x,y,z+.019,pitch*rng.uniform(.34,.45),
                          (depth-.14)*.18,rng.uniform(.051,.096),rng.choice(crust))
        representation = "photo_observed_warm_bakery_trays"
    else:
        raise ValueError("Unsupported shaped retail fixture: " + str(spec["mode"]))
    obj = mesh.finish(root, bevel=.002)
    obj["representation"] = representation
    return {"id": root.name, "stock_units": mesh.products, "dimensions_m": spec["dimensions_m"],
            "photo_style": spec.get("photo_style", spec["mode"])}
