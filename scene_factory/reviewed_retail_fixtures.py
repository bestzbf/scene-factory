"""Explicit, deterministic shelf replacements for reviewed source preparation.

Physical decks, small uprights and merchandise on both sides and the endcaps.
All dimensions are local metres; no view-dependent geometry or photo overlays.
"""
import math
import random
import bpy
from retail_merchandising import plan_shelf_stock
from retail_stock_geometry import Mesh
from retail_refinement import _materials, _unit, stable_seed
from generate_scene import material


def varied_stock(mesh, lo, hi, kind, rng, mats, facing=-1, top=False):
    """A fixed physical assortment; never conditioned on the active camera."""
    choices = {'snack': ['snack','snack','cup','box'],
               'household': ['box','box','cup'],
               'beverage': ['can','can','beverage']}
    selected = rng.choice(choices.get(kind, [kind]))
    available = hi[2]-lo[2]
    hi = list(hi)
    hi[2] = lo[2]+available*rng.uniform(.65,1)
    if top and selected == 'cup':
        layers = rng.choice((1,2,3))
        h = (hi[2]-lo[2])/layers
        for layer in range(layers):
            _unit(mesh,[lo[0],lo[1],lo[2]+layer*h],
                  [hi[0],hi[1],lo[2]+(layer+1)*h],selected,rng,mats,facing)
    else:
        _unit(mesh,lo,hi,selected,rng,mats,facing,
              tile_indices=[16,17,18,19,20] if selected in ('can','beverage') else None,
              atlas_top_origin=selected in ('can','beverage'))


def _shelf_can(mesh, x, y, z, radius, height, rng, printed, metal, tab, tiles=(16,17,18,19,20)):
    index = len(mesh.faces)
    mesh.can(x, y, z, radius, height, printed, metal, tab)
    tile = rng.choice(tiles)
    tx, ty = tile % 8, 7 - tile // 8
    for i in range(index, len(mesh.faces)):
        if mesh.materials[mesh.indices[i]] == printed:
            mesh.uvs[i] = [((tx+.025+u*.95)/8, (ty+.025+v*.95)/8) for u,v in mesh.uvs[i]]


def _assorted_deck(mesh, length, depth, margin, bottom, height, pitch, kind, rng, mats, *,
                   top, double_sided, endcaps, observation):
    if double_sided:
        sides=((-depth/2,-.025),(depth/2,.025))
    else:
        sides=((-depth/2,depth/2-.027),)
    facings = []
    count_before = mesh.products
    for front,back in sides:
        face_count = 0
        for item in plan_shelf_stock(-length/2+margin,length/2-margin,front,back,bottom,height,
                                     pitch,kind,rng,top=top,
                                     max_rows=8 if observation and observation['depth_rows'] > 0 else 5,
                                     observation=observation):
            if _unit(mesh,item.low,item.high,item.kind,rng,mats,1 if front>back else -1,
                     max_facings=1,item=item) and item.depth_row == 0:
                face_count += 1
        facings.append(face_count)
    main_units = mesh.products-count_before
    if endcaps and (main_units or observation is None):
        for sign in (-1,1):
            start=len(mesh.vertices)
            for item in plan_shelf_stock(-depth/2+.014,depth/2-.014,-.076,.076,bottom,height,
                                         pitch,kind,rng,top=top,max_rows=1):
                _unit(mesh,item.low,item.high,item.kind,rng,mats,max_facings=1,item=item)
            for index in range(start,len(mesh.vertices)):
                x,y,z=mesh.vertices[index]
                mesh.vertices[index]=(sign*(length/2-.10+y),-sign*x,z)
    return {'facings_per_side': facings, 'stock_units': mesh.products-count_before,
            'endcap_units': mesh.products-count_before-main_units}


def replace_shelf(root, spec, atlas, scene_id):
    length, depth, height = spec['dimensions_m']
    if not (.5 <= length <= 12 and .18 <= depth <= 1.4 and .7 <= height <= 2.5):
        raise ValueError('Invalid reviewed shelf dimensions')
    for obj in list(root.children_recursive):
        bpy.data.objects.remove(obj, do_unlink=True)
    # The shelf frame is rebuilt in physical local coordinates.
    root.scale = (1,1,1)
    root.rotation_euler = (0,0,math.radians(spec['rotation_z_deg']))
    root.location = spec['position']
    white = material('Reviewed_ShelfFrame', spec.get('frame_color',(.70,.71,.66)), .6)
    green = material('Reviewed_ShelfRail', spec.get('rail_color',(.035,.33,.095)), .5)
    metal = material('Reviewed_ShelfUpright', (.48,.5,.46), .38, .35)
    mesh = Mesh('ReviewedShelf_'+root.name)
    endcaps = spec.get('endcaps',True)
    margin = .20 if endcaps else .035
    double_sided=spec.get('double_sided',False)
    peg_stock = double_sided and spec.get('peg_stock', False)
    style = spec.get('photo_style')
    wire = style in {'wire_blue_plinth', 'wire_green_baskets', 'wire_can_rack'}
    peg_aisle = peg_stock and style == 'wire_blue_plinth'
    can_rack = style == 'wire_can_rack' and spec.get('kind') == 'can'
    if style == 'wire_blue_plinth':
        plinth=material('PhotoRetailBluePlinth',(.033,.145,.48),.34,.15)
        mesh.box((0,0,.052),(length-.006,depth-.014,.101),plinth)
    if style == 'wire_green_baskets':
        green=material('PhotoRetailBasketGreen',(.18,.39,.027),.47)
    if spec.get('back_panel') and (double_sided or not wire):
        panel_y=0 if double_sided else depth/2-.014
        panel_length=length-2*margin if double_sided else length
        mesh.box((0,panel_y,height/2),(panel_length,.025,height),white)
    if spec.get('header_color'):
        header=material('Reviewed_Header_'+root.name,spec['header_color'],.45)
        mesh.box((0,0,height-.08),(length,depth,.16),header)
    mats = _materials(atlas)
    rng = random.Random(stable_seed(scene_id, root.name, 41))
    kind = spec.get('kind','snack')
    levels = spec.get('levels',5)
    if not isinstance(levels,int) or levels < 1 or levels > 12:
        raise ValueError('Shelf levels must be an integer from 1 to 12')
    varied = spec.get('stock_style') == 'reference_mixed'
    assorted = spec.get('stock_style') == 'photo_assortment'
    tier_observations = spec.get('stock_tiers', {})
    tier_stock = {}
    if varied or assorted:
        mats=(mats[0],mats[1],material('Reviewed_SilverCanTop',(.62,.66,.67),.24,.65))
    if can_rack:
        can_metal = material('PhotoRetailCanAluminium', (.56,.61,.64), .24, .82)
        can_tab = material('PhotoRetailCanPullTab', (.38,.43,.46), .31, .66)
    bays=max(1,math.ceil(length/1.4))
    for bay in range(bays+1):
        x=-length/2+.018+bay*(length-.036)/bays
        for y in (-depth/2+.018,depth/2-.018):
            mesh.box((x,y,height/2),(.014 if wire else .025,)*2+(height,),metal)
    hanging_runs = min(3, max(0, levels-3)) if peg_aisle else min(3, levels-1)
    bay_height = (height-.07)/max(1,levels-1)
    for tier in range(levels):
        z = height if levels == 1 else .07 + bay_height*tier
        shelf_depth = (depth*.67 if peg_aisle and tier == levels-1 else
                       depth*.75 if peg_aisle and tier >= levels-1-hanging_runs else depth)
        mesh.box((0,0,z),(length,shelf_depth,.018 if wire else .025),white)
        for y in (-shelf_depth/2,shelf_depth/2):
            mesh.box((0,y,z+.005),(length,.011,.025 if wire else .035),green)
            if wire and tier:
                label = material('PhotoRetailPaperPriceRail', (.78,.8,.76), .53)
                for index in range(max(1, int(length/.24))):
                    x = -length/2+.11+index*.24
                    if x+.023 < length/2:
                        mesh.box((x,y*.994,z+.009),(.042,.009,.018),label)
        if endcaps:
            for x in (-length/2,length/2):mesh.box((x,0,z+.005),(.014,depth,.035),green)
        if wire and tier < levels-1:
            for x in (-length/2+.011,length/2-.011):
                fence_height = .10 if style == 'wire_green_baskets' else .065
                mesh.box((x,0,z+fence_height),(.006,shelf_depth-.022,.006),white)
                for index in range(1, max(2,int(shelf_depth/.046))):
                    y = -shelf_depth/2+index*.044
                    if y < shelf_depth/2-.014:
                        mesh.box((x,y,z+fence_height*.50),(.005,.005,fence_height),white)
        if peg_aisle and levels-1-hanging_runs <= tier < levels-1:
            # The packages are suspended from pegs above these decks. Filling
            # the same bays with full-depth boxes conceals the hanging face.
            continue
        cell = spec.get('stock_cell_m', .075 if kind=='beverage' else .10)
        if tier==levels-1:cell=spec.get('top_cell_m',cell)
        h = min(.20, bay_height-.04)
        if tier==levels-1:h=spec.get('top_height',.17)
        if tier==levels-1 and spec.get('top_groups'):
            for group in spec['top_groups']:
                start,end=group['interval_m'];group_kind=group['kind']
                n=max(1,int((end-start)/group.get('cell_m',.15)))
                rows=group.get('rows',3);layers=group.get('layers',1)
                unit_h=group.get('height_m',.22)
                for i in range(n):
                    for j in range(rows):
                        x=-length/2+start+(i+.5)*(end-start)/n
                        y=-depth/2+(j+.5)*depth/rows
                        w=(end-start)/n*.89;d=depth/rows*.80
                        for layer in range(layers):
                            bottom=z+.014+layer*unit_h
                            if group_kind=='blue_box':
                                blue=material('Reviewed_LunchboxBlue',(.025,.40,.62),.32)
                                mesh.box((x,y,bottom+unit_h/2),(w,d,unit_h*.92),blue)
                                mesh.box((x,y,bottom+unit_h*.94),(w*1.015,d*1.015,.009),blue)
                            else:
                                first=len(mesh.vertices)
                                package_depth=min(d,.055) if group_kind=='snack' else d
                                _unit(mesh,[x-w/2,y-package_depth/2,bottom],[x+w/2,y+package_depth/2,bottom+unit_h],group_kind,rng,mats)
                                if group_kind=='snack':
                                    theta=math.pi/2+rng.uniform(-.28,.28)
                                    for k in range(first,len(mesh.vertices)):
                                        vx,vy,vz=mesh.vertices[k];dx,dy=vx-x,vy-y
                                        mesh.vertices[k]=(x+dx*math.cos(theta)-dy*math.sin(theta),y+dx*math.sin(theta)+dy*math.cos(theta),vz)
            continue
        observation = tier_observations.get(tier)
        if assorted and (not can_rack or observation is not None):
            bottom = z+(.010 if wire else .0135)
            stock_kind = kind if tier==levels-1 else spec.get('lower_stock_kind',kind)
            tier_stock[tier] = {'tier': tier, 'observation': observation, **_assorted_deck(
                mesh,length,shelf_depth,margin,bottom,h,cell,stock_kind,rng,mats,
                top=tier==levels-1,double_sided=double_sided,endcaps=endcaps,observation=observation)}
            continue
        # Multiple rows across the depth, with printed products on both sides.
        nx=max(1,int((length-2*margin)/cell)); ny=max(2,int(shelf_depth/.11))
        if double_sided:ny=2*max(1,int((shelf_depth/2-.025)/.11))
        for i in range(nx):
            for j in range(ny):
                if tier==levels-1 and kind=='beverage' and spec.get('top_gaps') and (i//4+j//2)%6==0:
                    continue
                x=-length/2+margin+(i+.5)*(length-2*margin)/nx
                y=-shelf_depth/2+(j+.5)*shelf_depth/ny
                w=(length-2*margin)/nx*.95; d=shelf_depth/ny*.90
                if double_sided:
                    rows=ny//2;zone=shelf_depth/2-.025
                    y=(-1 if j<rows else 1)*(.025+(j%rows+.5)*zone/rows)
                    d=zone/rows*.90
                if can_rack:
                    if rng.random() < (.06 if tier == levels-1 else .19):
                        continue
                    _shelf_can(mesh, x, y, z+.015, min(w,d)*.455,
                               h*rng.uniform(.81,.99), rng, mats[0], can_metal, can_tab,
                               range(8,16) if assorted else (16,17,18,19,20))
                elif varied:
                    # Adjacent facings form product groups instead of a random
                    # colour chessboard. Stable groups repeat across all views.
                    group_rng=random.Random(stable_seed(scene_id,root.name,1000+tier*100+i//3))
                    stock_kind=kind if tier==levels-1 else spec.get('lower_stock_kind',kind)
                    if wire and kind == 'household':
                        stock_kind = group_rng.choice(('beverage','household','snack','box'))
                    if peg_stock and tier < levels-1:
                        stock_kind = group_rng.choice(('snack','mixed','cup'))
                    varied_stock(mesh,[x-w/2,y-d/2,z+.014],[x+w/2,y+d/2,z+.014+h],stock_kind,group_rng,mats,1 if y>0 else -1,tier==levels-1)
                else:
                    _unit(mesh,[x-w/2,y-d/2,z+.014],[x+w/2,y+d/2,z+.014+h],kind,rng,mats,1 if y>0 else -1)
        if endcaps:
            for sign in (-1,1):
                for j in range(max(2,int(depth/.095))):
                    n=max(2,int(depth/.095)); y=-depth/2+(j+.5)*depth/n
                    # Rotate each endcap package around local Z so labels face aisle.
                    start=len(mesh.vertices)
                    fn=varied_stock if varied else _unit
                    end_kind=kind if tier==levels-1 else spec.get('lower_stock_kind',kind)
                    fn(mesh,[-depth/n*.44,-.08,0],[depth/n*.44,.08,h],end_kind,rng,mats)
                    for k in range(start,len(mesh.vertices)):
                        vx,vy,vz=mesh.vertices[k]
                        mesh.vertices[k]=(sign*(length/2-.10)+sign*vy,y-sign*vx,z+.014+vz)
    if peg_stock and hanging_runs:
        # Hanging packets are separate UV-mapped solid shapes below the front
        # rails. Both aisles share the same geometry; none is a projection.
        packet_h = min(.17, bay_height*.70)
        count = max(1, int((length-2*margin)/.125))
        pitch = (length-2*margin)/count
        for side in (-1, 1):
            y = side*(depth/2-.033)
            for run in range(1, hanging_runs+1):
                tier = levels-1-run
                z = height-bay_height*(run-1)-.032
                mesh.box((0,y,z),(length-2*margin,.012,.012),metal)
                observation = tier_observations.get(tier)
                if observation is not None:
                    if not peg_aisle:
                        # This deck already used the visible facings.
                        continue
                    before = mesh.products
                    items = plan_shelf_stock(-length/2+margin,length/2-margin,y-.029,y+.029,
                                             z-.012-packet_h,packet_h,pitch,'snack',rng,
                                             max_rows=1,observation=observation)
                    for item in items:
                        _unit(mesh,item.low,item.high,'snack',rng,mats,side,max_facings=1,item=item)
                    count = mesh.products-before
                    record = tier_stock.setdefault(tier, {'tier':tier,'observation':observation,
                                                          'facings_per_side':[],'stock_units':0,
                                                          'endcap_units':0})
                    record['facings_per_side'].append(count)
                    record['stock_units'] += count
                    continue
                for index in range(count):
                    if rng.random() < .17:
                        continue
                    x = -length/2+margin+(index+.5)*pitch
                    if peg_aisle:
                        mesh.box((x, y-side*.018, z-.013), (.004,.047,.004), metal)
                    upper = z - .012
                    lower = upper - packet_h*rng.uniform(.74, 1.)
                    _unit(mesh, [x-pitch*.39,y-.022,lower],
                          [x+pitch*.39,y+.022,upper], 'snack', rng, mats, side)
    obj=mesh.finish(root,bevel=0)
    obj['representation']='reviewed_physical_stock_shelf'
    return {'id':root.name,'stock_units':mesh.products,'dimensions_m':spec['dimensions_m'],'mesh':obj.name,
            'stock_by_tier': [tier_stock[tier] for tier in sorted(tier_stock)]}


def replace_fridge(root, spec, atlas, scene_id):
    width,depth,height=spec['dimensions_m']
    for obj in list(root.children_recursive):bpy.data.objects.remove(obj,do_unlink=True)
    root.scale=(1,1,1);root.location=spec['position'];root.rotation_euler=(0,0,math.radians(spec['rotation_z_deg']))
    mesh=Mesh('ReviewedFridge_'+root.name)
    frame=material('ReviewedFridgeFrame_'+root.name,spec.get('frame_color',(.42,.02,.025)),.4)
    inner=material('ReviewedFridgeInside',(.64,.67,.64),.55)
    mats=_materials(atlas);rng=random.Random(stable_seed(scene_id,root.name,41))
    mesh.box((0,depth/2-.025,height/2),(width,.05,height),inner)
    for x in (-width/2+.025,width/2-.025):mesh.box((x,0,height/2),(.05,depth,height),frame)
    for z in (.04,height-.07):mesh.box((0,0,z),(width,depth,.08 if z<.1 else .14),frame)
    if spec.get('roof_color'):
        roof=material('ReviewedFridgeRoof_'+root.name,spec['roof_color'],.55)
        mesh.box((0,0,height-.006),(width-.02,depth-.02,.012),roof)
    tier_observations = spec.get('stock_tiers', {})
    tier_stock = []
    levels = spec.get('levels',5) if tier_observations else 5
    spacing = (height-.45)/levels
    for tier in range(levels):
        z=.15+tier*spacing
        mesh.box((0,0,z),(width-.08,depth-.05,.025),inner)
        if spec.get('stock_style') == 'photo_assortment':
            clearance = min(.30,spacing-.04)
            observation = tier_observations.get(tier)
            before = mesh.products
            facings = 0
            for item in plan_shelf_stock(-width/2+.05,width/2-.05,-depth/2+.068,depth/2-.032,
                                         z+.0135,clearance,spec.get('stock_cell_m',.085),
                                         'beverage',rng,
                                         max_rows=8 if observation and observation['depth_rows'] > 0 else 2,
                                         observation=observation):
                if _unit(mesh,item.low,item.high,item.kind,rng,mats,max_facings=1,item=item) and item.depth_row == 0:
                    facings += 1
            tier_stock.append({'tier':tier,'observation':observation,'facings_per_side':[facings],
                               'stock_units':mesh.products-before})
            continue
        n=max(2,int((width-.1)/.075))
        for j in range(2):
            for i in range(n):
                x=-width/2+.05+(i+.5)*(width-.1)/n;y=-depth/2+.08+j*.13
                _unit(mesh,[x-.031,y-.045,z+.014],[x+.031,y+.045,z+.24],'beverage',rng,mats)
    # Thin real glass front; products remain explicit meshes behind it.
    glass=material('ReviewedFridgeGlass',(.86,.93,.92),.08)
    shader=next(n for n in glass.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    shader.inputs['Transmission Weight'].default_value=1;shader.inputs['IOR'].default_value=1.45
    if spec.get('photo_style') == 'lit_cooler':
        strip=material('PhotoCoolerCoolStrip',(.20,.52,.92),.24,emission=2.5)
        for x in (-width/2+.059,width/2-.059):
            mesh.box((x,-depth/2+.095,height*.52),(.011,.009,height*.78),strip)
        mesh.box((0,-depth/2+.103,height-.175),(width-.15,.010,.011),strip)
    doors = spec.get('door_count', 1)
    if doors == 1:
        mesh.box((0,-depth/2-.006,height/2),(width-.09,.006,height-.23),glass)
        mesh.box((width/2-.09,-depth/2-.025,height*.5),(.025,.035,.4),frame)
    else:
        panel_width = (width-.1)/doors
        for i in range(doors):
            left = -width/2+.05+i*panel_width
            mesh.box((left+panel_width/2,-depth/2+.044,height/2),(panel_width-.025,.008,height-.23),glass)
            if i:
                mesh.box((left,-depth/2+.043,height/2),(.025,.04,height-.20),frame)
            mesh.box((left+panel_width-.08,-depth/2+.020,height/2),(.025,.024,.4),frame)
    obj=mesh.finish(root,bevel=0);obj['representation']='reviewed_physical_glass_fridge'
    return {'id':root.name,'stock_units':mesh.products,'dimensions_m':spec['dimensions_m'],'door_count':doors,
            'stock_by_tier':tier_stock}
