"""Regression tests for exact bounded sparsity after block -> projection apportionment."""
import math
import pathlib
import sys
import unittest
import torch

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'task1'))
import literature_alloc as literature

class FakeProjection:
    def __init__(self,n):
        self.weight=torch.empty(n,dtype=torch.float16)

class TestLiteratureAllocation(unittest.TestCase):
    def fixture(self):
        # Realistic disparate projection sizes and an 85% boundary,
        # including unequal integer remainders across projections.
        mods={}
        sizes=[3072,1233,1217,3072,4403,4439,4399]
        for block in range(8):
            for j,n in enumerate(sizes):
                mods[f'model.layers.{block}.test.proj{j}']=FakeProjection(n+block*17)
        return mods

    def check(self,method,sparsity):
        mods=self.fixture()
        metrics={i:float((i*7)%11+1) for i in range(8)}
        allocation,details=literature.block_allocation(mods,metrics,method,sparsity)
        expected=round(sum(x.weight.numel() for x in mods.values())*sparsity)
        self.assertEqual(sum(allocation.values()),expected)
        self.assertEqual(details['target_zeros'],expected)
        by_block={}
        for name,proj in mods.items():
            n=proj.weight.numel();k=allocation[name]
            self.assertGreaterEqual(k,math.ceil(.10*n),name)
            self.assertLessEqual(k,math.floor(.85*n),name)
            b=literature.block_of(name)
            by_block[b]=by_block.get(b,0)+k
        for b,n in by_block.items():
            self.assertEqual(n,details['exact_block_zeros'][str(b)])

    def test_owl_50(self): self.check('owl',.5)
    def test_owl_75(self): self.check('owl',.75)
    def test_alpha_50(self): self.check('alpha',.5)
    def test_alpha_75(self): self.check('alpha',.75)

    def test_boundary_projection_upper_capacity(self):
        # A block at exact capacity must never overallocate its smallest projection.
        mods={f'model.layers.0.att.proj{i}':FakeProjection(n)
              for i,n in enumerate([11,13,17,23,29,31,37])}
        mx=sum(math.floor(.85*p.weight.numel()) for p in mods.values())
        alloc,diag=literature.block_allocation(mods,{0:2.0},'alpha',mx/sum(p.weight.numel() for p in mods.values()))
        self.assertLessEqual(sum(alloc.values()),mx)
        for name,p in mods.items():
            self.assertLessEqual(alloc[name],math.floor(.85*p.weight.numel()))

if __name__=='__main__':unittest.main()
