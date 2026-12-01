"""Deterministic placement of ordinary retail merchandise on one physical deck."""

from dataclasses import dataclass
import math


# Atlas rows in image order, from top to bottom.
PACKAGING_ROWS = ('snack', 'beverage', 'cup', 'household', 'gift', 'tobacco', 'box', 'flat_box')

PRODUCT_MIX = {
    'snack': ('snack', 'snack', 'snack', 'box', 'flat_box', 'cup'),
    'beverage': ('beverage', 'beverage', 'beverage', 'can', 'can'),
    'can': ('can',),
    'cup': ('cup', 'cup', 'cup', 'cup', 'flat_box'),
    'household': ('box', 'box', 'flat_box', 'beverage', 'pouch'),
    'gift': ('box', 'box', 'box', 'flat_box'),
    'tobacco': ('box', 'box', 'box', 'flat_box'),
    'box': ('box', 'box', 'box', 'flat_box', 'snack'),
    'mixed': ('box', 'snack', 'snack', 'flat_box', 'cup', 'beverage', 'can'),
}

# Typical depth relative to package width, and the range of upright heights in metres.
PRODUCT_SIZES = {
    'box': (.76, .090, .235),
    'flat_box': (1.10, .025, .068),
    'pouch': (.55, .120, .245),
    'snack': (.52, .085, .220),
    'cup': (1.02, .058, .140),
    'can': (1.01, .085, .149),
    'beverage': (1.03, .145, .275),
}


@dataclass(frozen=True)
class StockItem:
    low: tuple
    high: tuple
    kind: str
    tile: int
    body: int
    yaw: float
    print_top: bool
    depth_row: int


def _run_length(rng):
    return rng.choices((1, 2, 3, 4, 5), (2, 4, 5, 3, 1))[0]


def _default_runs(left, right, pitch, rng, top):
    offset = left + rng.uniform(.004, .018)
    while right-offset >= .041:
        width = min(right-offset-.005, max(.038, pitch*rng.uniform(.71, 1.26)))
        gap = max(.004, width*rng.uniform(.045, .12))
        count = min(_run_length(rng), 1+int(max(0.,right-.005-offset-width)/(width+gap)))
        yield width, [offset+column*(width+gap) for column in range(count)]
        offset += count*(width+gap) + rng.uniform(.012,.040)
        if rng.random() < (.25 if top else .15):
            offset += pitch*rng.uniform(.42, .96)


def _observed_runs(left, right, pitch, facings, coverage, rng):
    """Keep the observed count and occupied width whenever both fit the deck."""
    width = right-left
    min_package, gap = .035, .004
    count = facings if facings > 0 else max(1, round(width*coverage/(100*pitch)))
    count = min(count, int((width-gap)/(min_package+gap)))
    if count <= 0:
        return
    covered = count*pitch if coverage < 0 else width*coverage/90
    total = min(width-(count+1)*gap, count*max(.13, 1.6*pitch))
    total = min(total, max(min_package*count, covered))
    runs = []
    remaining = count
    while remaining:
        size = min(remaining, _run_length(rng))
        runs.append((size, rng.uniform(.76, 1.26)))
        remaining -= size
    weighted_count = sum(size*weight for size, weight in runs)
    extra_gaps = [rng.uniform(.35, 1.4) for _ in range(len(runs)+1)]
    space = max(0., width-total-(count+1)*gap) / sum(extra_gaps)
    offset = left+gap+extra_gaps[0]*space
    for index, (size, weight) in enumerate(runs):
        package = min_package+weight*(total-min_package*count)/weighted_count
        yield package, [offset+column*(package+gap) for column in range(size)]
        offset += size*(package+gap)+extra_gaps[index+1]*space


def plan_shelf_stock(left, right, front, back, bottom, clearance, pitch, kind, rng, *,
                     top=False, max_rows=5, observation=None):
    """Pack short product runs with gaps and irregular replenishment depth.

    Coordinates and dimensions are in metres. Explicit empty observations
    yield no products. Unknown quantities use the usual merchandising prior.
    Output boxes are disjoint and stay in the deck's physical envelope.
    """
    depth = abs(back-front)
    if right-left < .044 or depth < .045 or clearance < .025:
        return []
    facing = 1 if back > front else -1
    products = PRODUCT_MIX.get(kind, PRODUCT_MIX['mixed'])
    facings, coverage, depth_rows = (-1,-1,-1) if observation is None else (
        observation['facings'], observation['coverage_pct'], observation['depth_rows'])
    if 0 in (facings, coverage, depth_rows):
        return []
    runs = (_observed_runs(left,right,pitch,facings,coverage,rng)
            if facings > 0 or coverage > 0 else _default_runs(left,right,pitch,rng,top))
    items = []
    previous_tile = None
    for width, columns in runs:
        product = rng.choice(products)
        depth_factor, low_h, high_h = PRODUCT_SIZES[product]
        item_depth = min(depth*.81, max(.032, width*depth_factor*rng.uniform(.85, 1.12)))
        height = min(clearance, rng.uniform(low_h, high_h))
        # The photo classification controls the packaging family for
        # products such as boxed gifts or bottles of household cleaner.
        appearance = kind if kind in ('household', 'gift', 'tobacco') else product
        appearance = {'can':'beverage', 'pouch':'household'}.get(appearance, appearance)
        row = PACKAGING_ROWS.index(appearance)
        label = 8*row + rng.randrange(8)
        if label == previous_tile:
            label = 8*row + (label+1)%8
        previous_tile = label
        body = rng.randrange(6)
        print_top = product=='flat_box' or (product=='box' and rng.random()<.56)
        setback = max(0., min(depth-item_depth-.009, rng.uniform(.009, .047 if top else .034)))
        row_pitch = item_depth + rng.uniform(.010, .021)
        rows_available = min(max_rows, 1+max(0, math.floor(
            (depth-setback-item_depth-.006)/row_pitch)))
        if depth_rows > 0:
            rows = min(depth_rows, rows_available)
        else:
            missing_rows = rng.choices((0, 1, 2), (5, 4, 1) if top else (6, 3, 1))[0]
            rows = max(1, rows_available-missing_rows)
        for offset in columns:
            for depth_row in range(rows):
                if depth_row and rng.random()<(.03 if depth_rows > 0 else .11):
                    continue
                shift = min(depth-item_depth-.006, setback+depth_row*row_pitch+rng.uniform(0,.008))
                y = front + facing*shift
                y2 = y + facing*item_depth
                h = height*rng.uniform(.94,1.)
                items.append(StockItem(
                    (offset,min(y,y2),bottom),(offset+width,max(y,y2),bottom+h),
                    'snack' if product=='pouch' else product,label,body,
                    rng.uniform(-12.,12.) if rng.random()<.23 else rng.uniform(-2.5,2.5),
                    print_top,depth_row))
    return items
