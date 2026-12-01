"""Blender-only integration checks for shared scenes and real wall omissions."""
import sys
import unittest
from pathlib import Path

try:
    import bpy
except ImportError:
    bpy = None


@unittest.skipUnless(bpy is not None, 'Requires Blender Python')
class MultiviewRendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import generate_multiview
        from test_multiview import fixture
        cls.renderer = generate_multiview
        cls.fixture = staticmethod(fixture)

    def test_two_cameras_reuse_identical_geometry_and_real_opening(self):
        bundle = self.fixture()
        handles = self.renderer.build_scene(bundle)
        scene = handles['scene']
        cameras = handles['cameras']
        self.assertEqual(set(cameras), {'a', 'b'})
        self.assertEqual(cameras['a'].name, 'ReferenceCamera_a')
        self.assertEqual(cameras['b'].name, 'ReferenceCamera_b')
        self.assertNotEqual(tuple(cameras['a'].location), tuple(cameras['b'].location))
        original = {obj.as_pointer() for obj in scene.objects if obj.type in {'MESH', 'CURVE'}}
        self.renderer.set_view(scene, cameras['a'], bundle['views'][0], 800)
        self.assertEqual((scene.render.resolution_x, scene.render.resolution_y), (800, 600))
        self.renderer.set_view(scene, cameras['b'], bundle['views'][1], 800)
        self.assertEqual((scene.render.resolution_x, scene.render.resolution_y), (600, 800))
        self.assertEqual(original, {obj.as_pointer() for obj in scene.objects if obj.type in {'MESH', 'CURVE'}})
        room_surfaces = [obj.get('surface_id') for obj in handles['room'].children]
        self.assertNotIn('back', room_surfaces)
        self.assertIn('front', room_surfaces)
        self.assertIn('ceiling', room_surfaces)
        self.assertFalse(any(obj.name.startswith('EndWall') for obj in handles['room'].children))

    def test_preview_settings_use_real_lights_world_and_denoise(self):
        bundle = self.fixture()
        handles = self.renderer.build_scene(bundle)
        self.renderer.configure_render(handles['scene'], bundle['shared_scene'], 64, 'CPU')
        self.assertTrue(handles['scene'].cycles.use_preview_denoising)
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == 'VIEW_3D':
                    self.assertTrue(area.spaces.active.shading.use_scene_lights)
                    self.assertTrue(area.spaces.active.shading.use_scene_world)

    def test_exterior_daylight_proxy_does_not_occlude_view_through_glass(self):
        from make_v2_examples import area
        bundle=self.fixture()
        depth=bundle['shared_scene']['base_scene']['room']['depth']
        bundle['shared_scene']['lights']=[area('OutsideProxy',[0,depth+.3,2],[0,1,1],200),area('InsideFixture',[0,2,2],[0,2,0],100)]
        bundle['shared_scene']['render']['replace_base_lights']=True
        handles=self.renderer.build_scene(bundle)
        self.assertFalse(bpy.data.objects['OutsideProxy'].visible_transmission)
        self.assertTrue(bpy.data.objects['InsideFixture'].visible_transmission)
        self.assertEqual(bpy.data.objects['OutsideProxy'].data.energy,200)
        self.assertEqual(handles['lighting']['exterior_proxy_transmission_hidden'],['OutsideProxy'])

    def test_fixture_appearance_requires_matching_geometry_and_no_double_light(self):
        from appearance_lighting import add_fixture_faces
        from make_v2_examples import area
        bundle = self.fixture()
        bundle['shared_scene']['lights'] = [area('Backed',[0,2,2],[0,2,0],100),
                                            area('Unbacked',[1.5,2,2],[1.5,2,0],100)]
        bundle['shared_scene']['render']['replace_base_lights'] = True
        handles = self.renderer.build_scene(bundle, appearance_policy='legacy')
        g = self.renderer.v2.g
        root = g.root_object('fixture')
        panel = g.box(root, 'diffuser', (0,2,2.025), (.55,.55,.02), g.material('white',(.8,.8,.8)), 0)
        lamp = bpy.data.objects['Backed']
        lamp.data.size = lamp.data.size_y = .5
        original_energy = lamp.data.energy
        records = add_fixture_faces(handles['scene'])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['backing'], panel.name)
        face = bpy.data.objects[records[0]['face']]
        self.assertTrue(face.visible_camera)
        self.assertFalse(face.visible_diffuse)
        self.assertFalse(face.visible_shadow)
        self.assertEqual(lamp.data.energy, original_energy)
        self.assertFalse(records[0]['additional_diffuse_emission'])

    def test_ceiling_and_exterior_proxy_are_not_visible_fixtures(self):
        from appearance_lighting import add_fixture_faces
        from make_v2_examples import area
        bundle = self.fixture()
        h = bundle['shared_scene']['base_scene']['room']['height']
        bundle['shared_scene']['lights'] = [area('NearCeiling',[0,2,h-.03],[0,2,0],100)]
        bundle['shared_scene']['render']['replace_base_lights'] = True
        handles = self.renderer.build_scene(bundle, appearance_policy='legacy')
        self.assertEqual(add_fixture_faces(handles['scene']), [])

    def test_photo_appearance_builds_optical_geometry_without_replacing_native_cabinet(self):
        from make_v2_examples import area
        from retail_surface_appearance import apply_photo_appearance

        bundle = self.fixture()
        shared = bundle['shared_scene']
        h = shared['base_scene']['room']['height']
        shared['lights'] = [area('Strip', [0, 2, h-.08], [0, 2, 0], 80),
                            area('Fill', [0, 3, h-.08], [0, 3, 0], 60)]
        for lamp in shared['lights']:
            lamp.update(shape='RECTANGLE', size=.9, size_y=.12)
        shared['render']['replace_base_lights'] = True
        handles = self.renderer.build_scene(bundle)
        g = self.renderer.v2.g
        body = g.material('NativeTestCabinet', (.7,.7,.7))
        open_chest = g.root_object('OpenChest')
        closed_chest = g.root_object('ClosedChest')
        open_chest.location = (-1, 2, 0)
        closed_chest.location = (1, 2, 0)
        for root in (open_chest, closed_chest):
            root['geometry_source'] = 'external_catalog_glb'
            handles['roots'].append(root)
        tub = g.box(open_chest, 'NativeTub', (0,0,.3), (1.4,.7,.6), body)
        for sign in (-1,1):
            g.box(open_chest, 'NativeRim', (0,sign*.325,.72), (1.4,.05,.24), body)
        g.box(closed_chest, 'ExistingLid', (0,0,.42), (1.4,.7,.84), body)
        layout = {'objects': [{'id': r.name, 'category': 'chest_freezer'}
                              for r in (open_chest, closed_chest)],
                  'retail_details': {'fixtures': [], 'appearance': {
                      'visible_strip_lights': ['Strip'],
                      'metal_floor': [{'finish': 'tread_plate', 'base_color': [.23,.25,.27],
                                       'roughness': .3}],
                      'glass_lid_freezers': [open_chest.name, closed_chest.name]}}}

        report = apply_photo_appearance(layout, handles)
        self.assertEqual(report['strip_lights'][0]['status'], 'added')
        self.assertEqual(report['metal_floor']['status'], 'applied')
        self.assertEqual(handles['lighting']['visible_fixture_faces'][0]['light'], 'Strip')
        self.assertEqual(bpy.data.objects['Strip'].data.energy, 80)
        self.assertEqual([row['status'] for row in report['glass_lids']],
                         ['added', 'top_surface_already_occupied'])
        self.assertEqual(tub.parent, open_chest)
        panes = [o for o in open_chest.children if o.get('photo_observed_glass_lid')]
        self.assertEqual(len(panes), 2)
        self.assertLessEqual(max(p.location.z + p.dimensions.z/2 for p in panes), .841)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MultiviewRendererTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
