#!/usr/bin/env python
# examples/stories.py with other checkpoints than stories15M: fewer key/value heads than query heads (stories260K has 4 for 8), and
# calibrated ranges cached per checkpoint. Small random checkpoints in llama2.c's format, on the host: no model files, no device.
#   .venv/bin/python test/test_stories.py
import os
os.environ.setdefault("MOCKCORAL", "1")       # never touch the USB device
import pathlib, struct, sys, tempfile, types, unittest
from unittest import mock
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "examples"))
import stories
from tinygrad import Tensor, nn
from tinygrad.helpers import getenv

DIM, HIDDEN, LAYERS, HEADS, VOCAB, CTX = 32, 48, 2, 4, 64, 16
TOK, TEXT = types.SimpleNamespace(encode=lambda t: [1 + ord(c) % (VOCAB - 1) for c in t]), "tiny|coral"

def checkpoint(kv_heads:int, seed:int=0):
  """a random llama2.c checkpoint, through examples/stories.py's loader"""
  kv, rng = kv_heads * (DIM // HEADS), np.random.default_rng(seed)
  shapes = [(VOCAB, DIM), (LAYERS, DIM), (LAYERS, DIM, DIM), (LAYERS, kv, DIM), (LAYERS, kv, DIM), (LAYERS, DIM, DIM), (LAYERS, DIM),
            (LAYERS, HIDDEN, DIM), (LAYERS, DIM, HIDDEN), (LAYERS, HIDDEN, DIM), (DIM,), (CTX, DIM // HEADS)]    # ..., norm, freqs_cis
  raw = b"".join((rng.normal(size=s) * (1 if len(s) == 1 or s == (LAYERS, DIM) else DIM ** -0.5)).astype(np.float32).tobytes() for s in shapes)
  with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d) / "random.bin"
    p.write_bytes(struct.pack("7i", DIM, HIDDEN, LAYERS, HEADS, kv_heads, VOCAB, CTX) + raw)
    return stories.load_checkpoint(p)

def logits(cfg, weights, wqkv:bool, change=lambda m: m) -> np.ndarray:
  """token by token through the KV cache; wqkv: tinygrad's one fused matmul (fuse_qkv's layout), else its separate wq, wk, wv"""
  with mock.patch.dict(os.environ, WQKV=str(int(wqkv))):
    getenv.cache_clear()
    model = change(stories.build(cfg, weights, nn.Linear, jit=False))
    out = np.concatenate([model(Tensor([[t]]), pos, float("nan")).numpy()[:, -1] for pos, t in enumerate([1, 5, 9, 60, 33])])
  getenv.cache_clear()
  return out

class TestStories(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    (pathlib.Path(tmp.name) / "models").mkdir()
    patch = mock.patch.object(stories, "ROOT", pathlib.Path(tmp.name))          # the calibration cache goes there
    patch.start()
    self.addCleanup(patch.stop)

  def test_fused_qkv_equals_separate_projections(self):
    for kv_heads in (4, 2, 1):
      with self.subTest(kv_heads=kv_heads):
        cfg, w = checkpoint(kv_heads)
        np.testing.assert_allclose(logits(cfg, w, wqkv=True), logits(cfg, w, wqkv=False), rtol=1e-3, atol=1e-4)

  def test_grouped_heads_in_uint8(self):
    cfg, w = checkpoint(kv_heads=2)
    text = "".join(chr(ord("?") + t) for t in (1, 5, 9, 60, 33))                # calibrated on the tokens it then sees
    tok = types.SimpleNamespace(encode=lambda s: [ord(c) - ord("?") for c in s])
    ref = logits(cfg, w, wqkv=True)
    got = logits(cfg, w, wqkv=True, change=lambda m: stories.coralize(m, cfg, w, text, tok))
    self.assertLess(np.abs(got - ref).mean(), 0.05 * np.abs(ref).mean())

  def test_ranges_are_cached_per_checkpoint(self):
    (cfg, a), (_, b) = checkpoint(4, seed=1), checkpoint(4, seed=2)
    ra, rb = stories.calibrate(cfg, a, TEXT, TOK), stories.calibrate(cfg, b, TEXT, TOK)
    self.assertNotEqual(ra, rb)
    self.assertNotEqual(ra, stories.calibrate(cfg, a, TEXT[::-1] + "!", TOK))
    with mock.patch.object(stories, "build", side_effect=AssertionError("calibrated again instead of reading the cache")):
      self.assertEqual((stories.calibrate(cfg, a, TEXT, TOK), stories.calibrate(cfg, b, TEXT, TOK)), (ra, rb))

if __name__ == "__main__":
  res = unittest.main(exit=False, verbosity=1).result
  print(f"{res.testsRun} tests, {len(res.failures) + len(res.errors)} failures")
  sys.exit(not res.wasSuccessful())
