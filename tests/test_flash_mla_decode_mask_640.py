# SPDX-License-Identifier: MIT
"""Run python tests/test_flash_mla_decode_mask_640.py with a rebuilt gfx936 wheel.

FLASH_MLA_X3_MASK_R10=1 selects the vectorized LDS mask before graph capture.
The device test also checks the launched symbols to catch a stale build.
"""

import importlib.util
import os
import unittest
from unittest.mock import patch


FLAG = "FLASH_MLA_X3_MASK_R10"


def zero_query_reference(kv, ids, sink):
    """Exact attention for zero queries, counting duplicates independently."""
    kv = kv.view(-1, 512)
    valid = (ids >= 0) & (ids < kv.size(0))
    values = kv[ids.masked_fill(~valid, 0).long()].float()
    total = (values * valid.unsqueeze(-1)).sum(dim=1)
    count = valid.sum(dim=1).float()
    denom = count[:, None] + (sink.exp() if sink is not None else 0)
    expected = total[:, None, :] / denom.masked_fill(count[:, None] == 0, 1).unsqueeze(-1)
    expected_lse = count.log().masked_fill(count == 0, float("inf"))
    return expected.expand(-1, 64, -1), expected_lse[:, None].expand(-1, 64)


class TestDecodeMask640(unittest.TestCase):
    def test_lane_map(self):
        # One wave covers 16 heads. Compare every scalar score coordinate with
        # the four vector reads, including the last group at offsets 636..639.
        for tile in range(10):
            for lane in range(64):
                scalar = [
                    64 * tile + (lane // 16) * 4 + (i % 4) + (i // 4) * 16
                    for i in range(16)
                ]
                vector = []
                for j in range(4):
                    base = tile * 64 + j * 16 + (lane // 16) * 4
                    self.assertEqual(base % 4, 0)
                    self.assertLess(base + 3, 640)
                    vector.extend(range(base, base + 4))
                self.assertEqual(vector, scalar)
        for token in (-(2**31), -1, 0, 1023, 1024, 2**31 - 1):
            self.assertEqual((token & 0xFFFFFFFF) < 1024, 0 <= token < 1024)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch with ROCm")
    @patch.dict(os.environ)
    def test_gfx936_decode(self):
        import torch

        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires a gfx936 device")
        if torch.cuda.get_device_properties("cuda").gcnArchName.split(":")[0] != "gfx936":
            self.skipTest("requires a gfx936 device")
        import flash_mla

        os.environ.pop("FLASH_MLA_BF16_DSA_FORCE_SPLITS", None)
        generator = torch.Generator(device="cuda").manual_seed(743291)
        opts = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
        kv = torch.rand((8, 128, 1, 512), **opts)
        sink = torch.linspace(-4, 4, 64, device="cuda", dtype=torch.float32)

        def compare(rows, *, width=640, lengths=False, use_sink=True, flag="1"):
            q = torch.randn((rows, 1, 64, 512), **opts)
            ids = torch.randint(1024, (rows, 1, width), dtype=torch.int32,
                                generator=generator, device="cuda")
            ids[:, :, 1::7] = -1
            ids[:, :, 3::11] = 1024
            ids[0].fill_(-1)
            ids[1].fill_(-1)
            ids[1, 0, [0, 63, 64, width - 1]] = 1023
            # With zero queries, repeated keys contribute once per occurrence.
            q[:3].zero_()
            limits = torch.full((rows,), width - 1, dtype=torch.int32, device="cuda") if lengths else None

            def run():
                meta, _ = flash_mla.get_mla_metadata()
                return flash_mla.flash_mla_with_kvcache(
                    q, kv, None, None, 512, meta, indices=ids, topk_length=limits,
                    attn_sink=sink if use_sink else None, is_fp8_kvcache=False,
                )

            os.environ.pop(FLAG, None)
            ref_out, ref_lse = run()
            os.environ[FLAG] = flag
            out, lse = run()
            self.assertTrue(torch.equal(ref_out.view(torch.int16), out.view(torch.int16)))
            self.assertTrue(torch.equal(ref_lse.view(torch.int32), lse.view(torch.int32)))

            # Independent FP32 oracle for empty rows, tile edges and mixed IDs.
            expected, expected_lse = zero_query_reference(
                kv, ids[:3, 0, :width - int(lengths)], sink if use_sink else None,
            )
            torch.testing.assert_close(out[:3, 0].float(), expected,
                                       rtol=2.01 / 128, atol=1e-3)
            torch.testing.assert_close(lse[:3, :, 0], expected_lse,
                                       rtol=8.01 / 65536, atol=1e-6)

        # One vector kernel per eligible batch size, none for control calls.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for bs in range(7, 17):
                compare(bs * 5)
            torch.cuda.synchronize()
        self.assertEqual(sum("DecodeVectorMask640" in e.name for e in prof.events()), 10)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for rows in (*range(5, 35, 5), 34, 36, 81, 85):
                compare(rows)
            compare(40, flag="0")
            compare(40, flag="10")
            compare(40, width=576)
            compare(40, lengths=True)
            compare(40, use_sink=False)
            os.environ["FLASH_MLA_BF16_DSA_FORCE_SPLITS"] = "2"
            compare(40)
            torch.cuda.synchronize()
        self.assertFalse(any("DecodeVectorMask640" in e.name for e in prof.events()))


if __name__ == "__main__":
    unittest.main()
