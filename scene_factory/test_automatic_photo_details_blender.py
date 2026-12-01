"""Real geometry check for automatic photo-derived retail detail."""
from pathlib import Path
import sys


def main():
    import bpy
    from mathutils import Vector
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from retail_refinement import apply_refinement
    from generate_scene import box, material
    bpy.ops.wm.read_factory_settings(use_empty=True)
    entries=[];objects=[]
    fixtures=[]
    for name,category,position,dims in [
        ('open_snack_shelf','shelf',[-2,3,0],[1.8,.7,1.7]),
        ('preserved_catalog_shelf','shelf',[-2,7,0],[1.5,.7,1.8]),
        ('preserved_wire_shelf','shelf',[-2,5,0],[1.5,.7,1.8]),
        ('perimeter_only_shelf','shelf',[0,6,0],[1.5,.7,1.8]),
        ('cooler_bank','glass_door_refrigerator',[-3.35,4,0],[.9,4.8,2.05]),
        ('long_y_shelf','double_sided_peg_shelf',[2.8,4,0],[.55,6.5,2.1]),
        ('glazed_entrance','storefront_glazing',[0,.1,0],[3,.12,2.6]),
        ('photo_bakery','bakery_display',[-2,1.2,0],[1.5,.48,1.6]),
        ('photo_chest','chest_freezer',[1.4,1.2,0],[1.45,.62,.85]),
        ('supported_shelf','shelf',[0,3,0],[1.5,.7,1.8]),
        ('carton','cardboard_box',[0,3,1.8],[.3,.3,.2]),
        ('middle_carton','cardboard_box',[0,3,.32],[.3,.3,.23]),
        ('right_refrigerator_end_column','structural_column',[2,3,0],[.3,.3,2.9])]:
        root=bpy.data.objects.new(name,None);bpy.context.collection.objects.link(root)
        root.location=position
        if name in {'preserved_catalog_shelf', 'supported_shelf'}:
            native = material('NativeShelf', (.4, .42, .45))
            for z in (.30, .95, 1.78):
                box(root, 'NativeDeck', (0,0,z), (1.5,.7,.04), native, 0)
            if name == 'preserved_catalog_shelf':
                box(root, 'AlreadyOccupiedStock', (0,0,.45), (.35,.7,.26), native, 0)
        elif name in {'preserved_wire_shelf', 'perimeter_only_shelf'}:
            native = material('WireShelf', (.4, .42, .45))
            for z in (.30, .95, 1.78):
                for y in (-.342, .342):
                    box(root, 'FrameRail', (0,y,z), (1.5,.016,.016), native, 0)
                for x in (-.742, .742):
                    box(root, 'FrameRail', (x,0,z), (.016,.7,.016), native, 0)
                if name == 'preserved_wire_shelf' and z != .30:
                    for row in range(-9, 10):
                        box(root, 'DeckSlat', (0,row*.035,z), (1.5,.016,.016), native, 0)
            if name == 'preserved_wire_shelf':
                box(root, 'NativeDeck', (0,0,.30), (1.5,.7,.04), native, 0)
                box(root, 'WireDeckObstruction', (0,0,1.108), (.35,.7,.30), native, 0)
        else:
            bpy.ops.mesh.primitive_cube_add(size=1)
            cube=bpy.context.object;cube.parent=root;cube.location=(0,0,dims[2]/2);cube.scale=dims
        entries.append({'id':name,'position':position,'dimensions':dims,'rotation_z_deg':90 if name=='open_snack_shelf' else 0})
        objects.append({'id':name,'category':category,'xy':position[:2],
                        'support_id':'supported_shelf' if name in {'carton','middle_carton'} else 'floor'})
        if category in {'shelf','double_sided_peg_shelf'}:
            fixtures.append({'object_id':name,'mode':'shelf','kind':'snack','levels':5,
                             'frame_color':[.65,.65,.65],'rail_color':[.03,.25,.06],
                             'back_panel':name=='long_y_shelf','endcaps':True,'stock_cell_m':.11,'top_height_m':.15})
        if category=='glass_door_refrigerator':
            fixtures.append({'object_id':name,'mode':'fridge','kind':'beverage','levels':5,
                             'frame_color':[.65,.65,.65],'rail_color':[.3,.3,.3],
                             'back_panel':True,'endcaps':False,'stock_cell_m':.11,'top_height_m':0})
    bundle={'scene_id':'automatic_test','shared_scene':{'base_scene':{
        'room':{'width':8,'depth':8,'height':3},'objects':entries}}}
    def observation(tier, facings, coverage, rows):
        return dict(tier=tier,view_id='view_01',facings=facings,coverage_pct=coverage,depth_rows=rows)

    native = next(spec for spec in fixtures if spec['object_id']=='preserved_catalog_shelf')
    native['levels'] = 3
    single_deck = next(spec for spec in fixtures if spec['object_id']=='open_snack_shelf')
    single_deck['levels'] = 1
    layout={'objects':objects,'room':bundle['shared_scene']['base_scene']['room'],
            'architecture':{'omit_surfaces':[],'front_wall':False},
            'retail_details':{'fixtures':fixtures,'structures':[],'floor_tiles':[],
                'stock_observations': [
                    {'object_id':'long_y_shelf','tiers':[observation(1,26,94,2), observation(4,0,0,0)]},
                    {'object_id':'preserved_catalog_shelf','tiers':[observation(1,14,92,1)]},
                    {'object_id':'cooler_bank','tiers':[observation(0,20,70,1)]},
                    {'object_id':'open_snack_shelf','tiers':[observation(0,12,87,1)]},
                ]}}
    atlas=Path(__file__).resolve().parents[1]/'docs/weidian/demo/batch/packaging_print.png'
    config={'schema_version':1,'atlas':str(atlas),'defaults':{'fixture_defaults':{'top_stock':True}},'scenes':{}}
    untouched=bpy.data.objects['preserved_catalog_shelf'].children[0].data
    report=apply_refinement(bundle,config,layout,
                            preserved_fixtures={'preserved_catalog_shelf', 'preserved_wire_shelf',
                                                'perimeter_only_shelf'},
                            photo_styles={'fixture_styles':{'photo_bakery':'warm_bakery_trays',
                                                           'photo_chest':'glass_lid_chest'}})
    assert report['photo_inferred_detail']
    assert report['stock_units']>100
    assert any(r['id']=='supported_shelf' and 'support retained' in r['reason'] for r in report['skipped'])
    assert bpy.data.objects.get('carton'), 'Explicit supported object was deleted'
    supported = next(r for r in report['fixtures'] if r['id']=='supported_shelf')
    assert supported['geometry_source']=='native_shelf_decks' and supported['stock_units']>=12
    stock = bpy.data.objects[supported['mesh']]
    assert not any(-.15 < v.co.x < .15 and -.15 < v.co.y < .15 and .32 < v.co.z < .55
                   for v in stock.data.vertices), 'Stock overlaps an explicit supported carton'
    assert abs(bpy.data.objects['middle_carton'].location.z-.32)<.001
    root=bpy.data.objects['open_snack_shelf'];inv=root.matrix_world.inverted()
    single = next(r for r in report['fixtures'] if r['id']=='open_snack_shelf')
    assert len(single['stock_by_tier'])==1 and single['stock_by_tier'][0]['facings_per_side']==[12]
    assert bpy.data.objects['preserved_catalog_shelf'].children[0].data==untouched
    native = next(r for r in report['fixtures'] if r['id']=='preserved_catalog_shelf')
    assert native['geometry_source']=='native_shelf_decks' and native['stock_units']>=12
    native_deck = next(row for row in native['stock_by_tier'] if row['tier'] == 1)
    assert native_deck['observation']['facings']==14 and 0<native_deck['stock_units']<=14
    stock = bpy.data.objects[native['mesh']]
    assert all(v.co.z <= 1.8 for v in stock.data.vertices)
    assert not any(-.175 < v.co.x < .175 and .322 < v.co.z < .578 for v in stock.data.vertices)
    wire = next(r for r in report['fixtures'] if r['id']=='preserved_wire_shelf')
    stock = bpy.data.objects[wire['mesh']]
    assert wire['geometry_source'] == 'native_shelf_decks' and wire['stock_units'] >= 12
    assert any(abs(v.co.z-.3215) < .001 for v in stock.data.vertices), 'Solid deck left empty'
    assert any(abs(v.co.z-.9595) < .001 for v in stock.data.vertices), 'Wire deck left empty'
    assert not any(-.175 < v.co.x < .175 and v.co.z >= .959 for v in stock.data.vertices)
    assert all(row['id'] != 'perimeter_only_shelf' for row in report['fixtures']), 'Hollow frame acquired stock'
    pts=[inv@o.matrix_world@Vector(c) for o in root.children_recursive if o.type=='MESH' for c in o.bound_box]
    assert max(p.z for p in pts)<=1.701 and min(p.z for p in pts)>=-.001
    column=bpy.data.objects['right_refrigerator_end_column']
    pts=[o.matrix_world@Vector(c) for o in column.children_recursive if o.type=='MESH' for c in o.bound_box]
    assert max(p.z for p in pts)<=2.901, 'Structural column acquired merchandise'
    assert all(not r['id'].endswith('column') for r in report['fixtures'])
    cooler=next(r for r in report['fixtures'] if r['id']=='cooler_bank')
    assert cooler['door_count']==6
    assert cooler['stock_by_tier'][0]['facings_per_side']==[20]
    root=bpy.data.objects['cooler_bank']
    glass_mesh=next(o for o in root.children_recursive if o.type=='MESH')
    glass_indices={i for i,slot in enumerate(glass_mesh.material_slots)
                   if slot.material.name.startswith('ReviewedFridgeGlass')}
    assert sum(p.material_index in glass_indices for p in glass_mesh.data.polygons)==6*6
    pts=[glass_mesh.matrix_world@Vector(c) for c in glass_mesh.bound_box]
    assert min(p.x for p in pts)>=-3.801 and max(p.x for p in pts)<=-2.899
    assert min(p.y for p in pts)>=1.599 and max(p.y for p in pts)<=6.401
    assert min(p.z for p in pts)>=-.001 and max(p.z for p in pts)<=2.051
    root=bpy.data.objects['long_y_shelf']
    pts=[o.matrix_world@Vector(c) for o in root.children_recursive if o.type=='MESH' for c in o.bound_box]
    assert min(p.x for p in pts)>=2.8-.55/2-.02 and max(p.x for p in pts)<=2.8+.55/2+.02
    assert min(p.y for p in pts)>=4-6.5/2-.02 and max(p.y for p in pts)<=4+6.5/2+.02
    assert min(p.z for p in pts)>=-.001 and max(p.z for p in pts)<=2.101
    panels=[]
    for obj in root.children_recursive:
        if obj.type!='MESH':continue
        for poly in obj.data.polygons:
            v=[obj.data.vertices[i].co for i in poly.vertices]
            if max(p.z for p in v)-min(p.z for p in v)>1 and max(p.x for p in v)-min(p.x for p in v)>3:
                panels.append(v)
    assert panels and all(abs(p.y)<.02 for face in panels for p in face), 'Gondola backing blocks an aisle face'
    gondola=next(r for r in report['fixtures'] if r['id']=='long_y_shelf')
    assert gondola['double_sided'] and gondola['stock_units']>100
    assert gondola['stock_by_tier'][1]['facings_per_side']==[26,26]
    assert gondola['stock_by_tier'][4]['stock_units']==0
    root=bpy.data.objects['glazed_entrance']
    meshes=[o for o in root.children_recursive if o.type=='MESH']
    pts=[o.matrix_world@Vector(c) for o in meshes for c in o.bound_box]
    assert min(p.x for p in pts)>=-1.501 and max(p.x for p in pts)<=1.501
    assert min(p.y for p in pts)>=.039 and max(p.y for p in pts)<=.161
    assert min(p.z for p in pts)>=-.001 and max(p.z for p in pts)<=2.601
    assert len(meshes)==1 and meshes[0]['representation']=='automatic_photo_inferred_glazing'
    assert any(n.inputs['Transmission Weight'].default_value>.9
               for o in meshes for slot in o.material_slots for n in slot.material.node_tree.nodes
               if n.type=='BSDF_PRINCIPLED'), 'Physical glass material was not created'
    assert any(r['id']=='photo_bakery' and r['stock_units']>20 for r in report['fixtures'])
    chest=bpy.data.objects['photo_chest'].children[0]
    assert any(slot.material.name.startswith('PhotoChestFreezerGlass') for slot in chest.material_slots)
    assert max(p[2] for p in chest.bound_box) <= .851
    print('AUTOMATIC_PHOTO_DETAILS_TEST_PASSED',report['stock_units'])


if __name__=='__main__':main()
