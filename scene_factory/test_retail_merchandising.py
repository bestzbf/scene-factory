import itertools
import random
import unittest

from retail_merchandising import plan_shelf_stock


class MerchandiseLayoutTests(unittest.TestCase):
    def test_photo_evidence_controls_facing_count_coverage_and_depth(self):
        def sample(facings, coverage_pct, depth_rows):
            observation = dict(facings=facings,coverage_pct=coverage_pct,depth_rows=depth_rows)
            return plan_shelf_stock(0.,3.,0.,.5,0.,.25,.1,'snack',random.Random(17),
                                    observation=observation)

        for observation in [(0,-1,-1),(-1,0,-1),(-1,-1,0)]:
            self.assertFalse(sample(*observation))
        sparse, dense = sample(6,22,1), sample(30,91,2)
        self.assertEqual(len(sparse),6)
        self.assertTrue(all(item.depth_row == 0 for item in sparse))
        front = [item for item in dense if item.depth_row == 0]
        self.assertEqual(len(front),30)
        self.assertGreater(len(dense),45)
        self.assertEqual(max(item.depth_row for item in dense),1)
        self.assertGreater(sum(item.high[0]-item.low[0] for item in front),2.6)
        for left,right in itertools.combinations(dense,2):
            self.assertFalse(all(min(left.high[i],right.high[i])>max(left.low[i],right.low[i])+1e-9
                                 for i in range(3)))

    def test_coverage_only_and_overfull_count_stay_within_physical_capacity(self):
        def sample(facings, coverage_pct):
            return plan_shelf_stock(-.21,.21,.12,-.12,0.,.20,.085,'beverage',random.Random(21),
                                    observation=dict(facings=facings,coverage_pct=coverage_pct,depth_rows=1))
        self.assertEqual(len(sample(-1,80)),4)
        capped = sample(192,100)
        self.assertGreater(len(capped),4)
        self.assertLess(len(capped),12)
        self.assertTrue(all(-.21 <= item.low[0] < item.high[0] <= .21 for item in capped))

    def test_product_runs_have_gaps_depth_variation_and_fixed_identities(self):
        def sample(seed):
            return plan_shelf_stock(-1.4,1.4,-.26,.25,.7,.24,.105,'mixed',
                                    random.Random(seed),top=True)

        items = sample(19)
        self.assertEqual(items,sample(19))
        self.assertNotEqual(items,sample(20))
        self.assertGreater(len(items),12)
        self.assertGreaterEqual(len({item.kind for item in items}),3)
        self.assertGreaterEqual(len({item.tile for item in items}),5)
        self.assertTrue(any(item.print_top for item in items))
        self.assertTrue(any(abs(item.yaw)>6 for item in items))
        columns = sorted({(item.low[0],item.high[0]) for item in items})
        self.assertTrue(any(right[0]-left[1]>.05 for left,right in zip(columns,columns[1:])))
        self.assertGreater(len({round(item.low[1],2) for item in items}),4)

    def test_both_aisle_sides_and_narrow_decks_keep_disjoint_support_envelopes(self):
        for front,back in ((-.26,-.025),(.26,.025),(-.10,.045),(0,.045)):
            with self.subTest(front=front):
                items=plan_shelf_stock(-.75,.75,front,back,.3,.25,.085,'beverage',random.Random(9))
                self.assertTrue(items)
                for item in items:
                    self.assertIn(item.kind,('beverage','can'))
                    self.assertTrue(8<=item.tile<16)
                    for i,(lower,upper) in enumerate(((-.75,.75),(min(front,back),max(front,back)),(.3,.55))):
                        self.assertGreaterEqual(item.low[i],lower-1e-9)
                        self.assertLessEqual(item.high[i],upper+1e-9)
                for left,right in itertools.combinations(items,2):
                    overlap=all(min(left.high[i],right.high[i])>max(left.low[i],right.low[i])+1e-9
                                for i in range(3))
                    self.assertFalse(overlap)


if __name__=='__main__':
    unittest.main()
