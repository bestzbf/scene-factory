import copy
import unittest
from unittest.mock import patch
from camera_alignment import fit_camera,parameters,project,align
from test_library_layout import fixture
from library_layout import expand_response,validate_layout,canonicalize_model_layout


class CameraAlignmentTests(unittest.TestCase):
    def test_bad_optional_hints_are_dropped_without_losing_a_valid_shared_scene(self):
        raw=fixture();before=copy.deepcopy(raw)
        anchor={'view_id':'view_01','object_id':'table','corner':'top_center','image_xy':[.4,.5],'confidence':.85}
        raw['camera_anchors']=[anchor,{**anchor,'confidence':.9},{**anchor,'object_id':'missing'},
                               {**anchor,'corner':'bottom_center'},
                               {**anchor,'corner':'bottom_center','image_xy':[.5,.6]}]
        cleaned,changes=canonicalize_model_layout(raw)
        self.assertEqual(cleaned['camera_anchors'],[{**anchor,'confidence':.9}])
        self.assertEqual(cleaned['objects'],before['objects'])
        self.assertEqual(cleaned['views'],before['views'])
        self.assertEqual(len(changes),3)
        validate_layout(cleaned)
        self.assertEqual(len(raw['camera_anchors']),5)

    def test_known_perspective_is_recovered_without_moving_geometry(self):
        truth={'position':[.2,.6,2.5],'target':[0,4,1.0],'lens_mm':24,'roll_degrees':1}
        world=[[-1,2,.2],[1,2,.2],[-1,2,1.6],[1,2,1.6],[-1.2,4,.1],[1.2,4,.1],[-1.2,4,1.8],[1.2,4,1.8]]
        pixels=project(world,parameters(truth),1280,720)[0]/[1280,720]
        initial=copy.deepcopy(truth);initial['position']=[.35,.5,2.4];initial['target']=[.15,4,1.2];initial['lens_mm']=25
        fitted,record=fit_camera(initial,world,pixels,[.95]*8,{'width':6,'depth':8,'height':3.2},1280,720)
        self.assertEqual(record['status'],'applied')
        self.assertLess(record['after_median_px'],1)
        self.assertIsNotNone(fitted)

    def test_camera_outside_the_entrance_can_only_fit_when_front_is_open(self):
        truth={'position':[-1.4,-.65,1.65],'target':[.3,3.1,1.2],'lens_mm':20,'roll_degrees':1}
        world=[[-1,2,.2],[1,2,.2],[-1,2,1.6],[1,2,1.6],[-1.2,4,.1],[1.2,4,.1],[-1.2,4,1.8],[1.2,4,1.8]]
        pixels=project(world,parameters(truth),1280,720)[0]/[1280,720]
        initial={**truth,'position':[-1.28,-.8,1.78],'lens_mm':21}
        room={'width':6,'depth':8,'height':3.2}
        closed,_=fit_camera(initial,world,pixels,[.95]*8,room,1280,720)
        self.assertIsNone(closed)
        fitted,record=fit_camera(initial,world,pixels,[.95]*8,room,1280,720,front_open=True)
        self.assertEqual(record['status'],'applied')
        self.assertLess(record['after_median_px'],1)
        self.assertLess(fitted['position'][1],0)

    def test_camera_with_conflicting_photo_landmarks_is_left_at_its_original_pose(self):
        raw=fixture()
        raw['views'][0].update(width=1280,height=720)
        raw['views'][0]['camera'].update(position=[0,5,2.2],target=[0,2,1])
        raw['objects'] = [
            {**raw['objects'][1], 'id':f'fixture_{i}', 'xy':xy}
            for i,xy in enumerate(([-1,3], [1,3], [0,1.5]))
        ]
        raw['camera_anchors'] = [
            {'view_id':'view_01','object_id':entry['id'],'corner':corner,
             'image_xy':[x,y],'confidence':.95}
            for entry, points in zip(raw['objects'], (
                [(0.86,0.08),(0.08,0.92)], [(0.14,0.10),(0.88,0.9)], [(0.53,0.92),(0.48,0.1)]))
            for corner,(x,y) in zip(('bottom_back_left','top_back_right'),points)
        ]
        cleaned,_=canonicalize_model_layout(raw)
        self.assertEqual(cleaned['views'],raw['views'])
        bundle=expand_response(cleaned)
        fitted,report=align(bundle,cleaned)
        self.assertEqual(report['view_01']['status'],'rejected')
        self.assertEqual(fitted,bundle)

    def test_sparse_or_unknown_landmarks_are_not_applied(self):
        raw=fixture();raw['camera_anchors']=[{'view_id':'view_01','object_id':'table','corner':'top_center',
                                              'image_xy':[.5,.5],'confidence':.9}]
        bundle=expand_response(raw);fitted,report=align(bundle,raw)
        self.assertEqual(bundle,fitted);self.assertEqual(report['view_01']['status'],'skipped')
        raw['camera_anchors'][0]['object_id']='unknown'
        with self.assertRaisesRegex(ValueError,'camera anchor'):validate_layout(raw)

    def test_camera_fit_that_hides_landmarks_behind_an_interior_wall_is_rejected(self):
        raw = fixture()
        view = raw['views'][0]
        view.update(width=1280, height=720)
        view['camera'].update(position=[.5, 1.5, 2.4], target=[1.4, 4, 1])
        raw['objects'] = [
            {**raw['objects'][1], 'id': f'fixture_{i}', 'xy': xy,
             'target_dimensions_m': [.4, .5, 1.4]}
            for i, xy in enumerate(([.6, 2.5], [1.3, 3.5], [1.9, 4.5]))
        ]
        raw['retail_details'] = {'structures': [
            {'id': 'partition', 'role': 'wall_segment', 'center_m': [0, 3, 1.5],
             'size_m': [.1, 5, 3], 'rotation_z_deg': 0, 'color': [.5, .5, .5]}
        ], 'fixtures': [], 'floor_tiles': []}
        raw['camera_anchors'] = [
            {'view_id': view['id'], 'object_id': entry['id'], 'corner': corner,
             'image_xy': [x, y], 'confidence': .95}
            for entry, x in zip(raw['objects'], (.2, .5, .8))
            for corner, y in (('bottom_center', .75), ('top_center', .35))
        ]
        bundle = expand_response(raw)
        moved = {**view['camera'], 'position': [-.5, 1.5, 2.4]}
        with patch('camera_alignment.fit_camera', return_value=(moved, {'status': 'applied'})):
            result, records = align(bundle, raw)
        self.assertEqual(result, bundle)
        record = records[view['id']]
        self.assertEqual(record['status'], 'rejected')
        self.assertEqual(record['reason'], 'fitted_camera_hides_landmarks_behind_wall')
        self.assertEqual(record['initial_occluded_anchors'], 0)
        self.assertEqual(record['fitted_occluded_anchors'], 6)

    def test_shared_shelf_offsets_are_checked_on_held_out_pixels_from_each_photo(self):
        from camera_alignment import _anchor_point, fit_shared_layout

        raw = fixture()
        raw['room'].update(width=8.,depth=8.,height=3.)
        raw['objects'] = [
            {**raw['objects'][1], 'id':f'shelf_{index}', 'category':'shelf',
             'xy':list(xy),'target_dimensions_m':[.66,.38,1.6]}
            for index,xy in enumerate(((-1.1,3.5),(1.1,4.3),(0.,5.3)))
        ]
        raw['views'] = [
            {**raw['views'][0], 'id':f'view_{i:02d}', 'source_image':f'input:view_{i:02d}',
             'width':1280,'height':720,'camera':{'position':p,'target':t,'lens_mm':22.,
             'roll_degrees':0.}}
            for i,(p,t) in enumerate((([0.,.5,2.1],[.22,4.,1.25]),
                                      ([.7,1.,2.2],[0.,4.4,1.15])),1)
        ]
        truth = copy.deepcopy(raw)
        for index,obj in enumerate(truth['objects']):
            obj['xy'][0] += (-.16,.19,.12)[index]
        truth['views'][0]['camera']['target'][0] -= .25
        truth['views'][1]['camera']['target'][2] -= .25
        known = expand_response(truth)
        raw['camera_anchors'] = []
        for view in truth['views']:
            for entry in known['shared_scene']['base_scene']['objects']:
                for corner in ('bottom_front_left','top_front_right','bottom_front_right'):
                    uv = project([_anchor_point(entry,corner)],parameters(view['camera']),1280,720)[0][0]
                    x,y=uv/[1280,720]
                    if 0<=x<=1 and 0<=y<=1:
                        raw['camera_anchors'].append({'view_id':view['id'], 'object_id':entry['id'],
                            'corner':corner,'confidence':.9,'image_xy':[float(x),float(y)]})
        bundle = expand_response(raw)
        revised,record = fit_shared_layout(bundle,raw)
        self.assertEqual(record['status'],'applied',record)
        self.assertEqual(record['holdout_count'],2)
        self.assertLess(sum(record['holdout_after_px720']),sum(record['holdout_before_px720'])*.3)
        self.assertEqual(revised['views'][0]['source_image'],raw['views'][0]['source_image'])
        self.assertEqual(revised['views'][0]['camera']['position'],raw['views'][0]['camera']['position'])
        self.assertGreater(revised['objects'][1]['xy'][0],raw['objects'][1]['xy'][0])


if __name__=='__main__':unittest.main()
