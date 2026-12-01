"""Plan reusable open shelving, end displays and counter racks for the retail catalog."""

import argparse
import itertools
import json
from pathlib import Path


def shelf_specs():
    families = (
        ('checkout', 'shelf', 'floor', 'wall', 'white_metal', 'shelf_board',
         (.62, .85, 1.12), (.24, .32), (.98, 1.24)),
        ('wall', 'shelf', 'floor', 'wall', 'grey_metal', 'shelf_board',
         (.85, 1.25, 1.72), (.29, .42), (1.68, 2.02)),
        ('aisle_end', 'wire_display_rack', 'floor', 'wire', 'dark_metal', 'dark_metal',
         (.52, .66, .84), (.17, .24), (1.14, 1.42)),
        ('floor_display', 'countertop_display_rack', 'floor', 'stepped', 'dark_metal', 'grey_metal',
         (.55, .76, .93), (.34, .45), (.86, 1.10)),
        ('counter_display', 'countertop_display_rack', 'surface', 'stepped', 'grey_metal', 'shelf_board',
         (.37, .55, .68), (.23, .33), (.46, .64)),
        ('open_display', 'display_rack', 'floor', 'wire', 'grey_metal', 'grey_metal',
         (.55, .82), (.32, .43), (.92, 1.28)),
        ('tobacco', 'tobacco_display', 'floor', 'wall', 'wood', 'light_wood',
         (.74, 1.05), (.26, .36), (1.55, 1.87)),
    )
    for family, category, placement, style, frame, board, widths, depths, heights in families:
        for index, size in enumerate(itertools.product(widths, depths, heights), 1):
            height = size[2]
            pitch = .22 if family == 'tobacco' else .27
            yield {
                'asset_id': f'stockable_{family}_{index:03d}', 'category': category,
                'archetype': 'merchandise_rack', 'placement': placement, 'size_m': size, 'seed': index,
                'params': {'style': style, 'frame': frame, 'board': board,
                           'levels': min(7, max(2, round(height/pitch)))},
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    specs = args.output/'specs'
    specs.mkdir(parents=True, exist_ok=True)
    for spec in shelf_specs():
        (specs/(spec['asset_id']+'.json')).write_text(json.dumps(spec, indent=2)+'\n')


if __name__ == '__main__':
    main()
