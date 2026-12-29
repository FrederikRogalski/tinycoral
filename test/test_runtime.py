#!/usr/bin/env python
# coral/runtime.py and coral/loop.py when a run goes wrong: what can't run is refused before the first transfer, and a program that
# fails between its transfers writes .coral.hung, so that the next EdgeTPU() re-initializes the chip (coral/recover.py). A fake device
# stands in for the stick, nothing touches USB.
#   .venv/bin/python test/test_runtime.py
import pathlib, sys, tempfile, unittest
from unittest import mock
from coral import device, loop, recover, runtime
from coral.device import EP_DATA_IN, TAG_INPUT, TAG_INSTRUCTIONS, TAG_INT0
from coral.executable import Hint
from coral.programs import _exe

IN, OUT, FENCE = Hint("dma", "INFEED", "INPUT", "x", 0, 8), Hint("dma", "OUTFEED", "OUTPUT", "y", 0, 4), Hint("fence", "INFEED")
SPILL, REFILL = Hint("dma", "OUTFEED", "SCRATCH", "s", 0, 16), Hint("dma", "INFEED", "SCRATCH", "s", 0, 16)
def exe(*hints): return _exe("EXECUTION_ONLY", bytes(16), list(hints))          # + the instructions before, the interrupt after

class Fake:
  """logs every transfer; number `fail` times out as coral/usbdev.py reports it. Its own AsyncBatch"""
  def __init__(self, fail:int|None=None, tag:int=TAG_INT0): self.log, self.fail, self.tag, self.batch = [], fail, tag, self
  def _transfer(self, *what):
    self.log.append(what)
    if len(self.log) - 1 == self.fail: raise RuntimeError("libusb_bulk_transfer: Operation timed out")
  def send(self, tag, data): self._transfer("out", tag, len(data))
  def read_output(self, n):
    self._transfer("in", n)
    return bytes([7] * n)
  def read_event(self):
    self._transfer("event")
    return self.tag, 0, 0
  def run(self, ops):
    for ep, d in ops: self._transfer(hex(ep), d if isinstance(d, int) else len(d))
    return [bytes([7] * d) if ep == EP_DATA_IN else None for ep, d in ops]

class Marker(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.hung = pathlib.Path(tmp.name) / ".coral.hung"
    patch = mock.patch.object(device, "HUNG", self.hung)
    patch.start()
    self.addCleanup(patch.stop)

class TestRunExecutable(Marker):
  # (CORAL_ASYNC, hints): everything queued at once; one blocking transfer at a time because of the switch, or because of a fence
  PATHS = [(1, (IN, OUT)), (0, (IN, OUT)), (1, (IN, FENCE, OUT))]

  def test_runs(self):
    for a, hints in self.PATHS:
      with self.subTest(asynchronous=a, hints=hints), mock.patch.object(runtime, "ASYNC", a):
        tpu = Fake()
        self.assertEqual(runtime.run_executable(tpu, exe(*hints), bytes(8)), bytes([7] * 4))
        self.assertEqual(len(tpu.log), 4)                     # instructions, input, output, interrupt
        self.assertFalse(self.hung.exists())

  def test_every_failed_transfer_marks_hung(self):
    for a, hints in self.PATHS:
      for k in range(4):
        with self.subTest(asynchronous=a, hints=hints, transfer=k), mock.patch.object(runtime, "ASYNC", a):
          with self.assertRaisesRegex(RuntimeError, "timed out"): runtime.run_executable(Fake(fail=k), exe(*hints), bytes(8))
          self.assertIn("EXECUTION_ONLY", self.hung.read_text())
          self.hung.unlink()

  def test_wrong_interrupt_marks_hung(self):
    with self.assertRaisesRegex(AssertionError, "interrupt"): runtime.run_executable(Fake(tag=TAG_INT0 + 1), exe(IN, FENCE, OUT), bytes(8))
    self.assertTrue(self.hung.exists())

  def test_refused_before_the_first_transfer(self):
    cases = [((IN, SPILL, FENCE, REFILL, OUT), 8, NotImplementedError), ((IN, SPILL, REFILL, OUT), 8, NotImplementedError),
             ((IN, OUT), 7, AssertionError), ((IN, FENCE, OUT), 7, AssertionError)]         # scratch memory; one input byte missing
    for a in (0, 1):
      for hints, n, err in cases:
        with self.subTest(asynchronous=a, hints=hints), mock.patch.object(runtime, "ASYNC", a):
          tpu = Fake()
          with self.assertRaises(err): runtime.run_executable(tpu, exe(*hints), bytes(n))
          self.assertEqual(tpu.log, [])
          self.assertFalse(self.hung.exists())

class TestRunLoop(Marker):
  def test_runs(self):
    tpu = Fake()
    self.assertEqual(loop.run_loop(tpu, exe(IN, OUT), [bytes(8)] * 3, prog=bytes(16)), [bytes([7] * 4)] * 3)
    self.assertEqual(tpu.log, [("out", TAG_INSTRUCTIONS, 16)] + [("out", TAG_INPUT, 8), ("in", 4)] * 3 + [("event",)])
    self.assertFalse(self.hung.exists())

  def test_every_failed_transfer_marks_hung(self):
    for k in range(8):
      with self.assertRaisesRegex(RuntimeError, "timed out"): loop.run_loop(Fake(fail=k), exe(IN, OUT), [bytes(8)] * 3, prog=bytes(16))
      self.assertIn("EXECUTION_ONLY", self.hung.read_text())
      self.hung.unlink()

  def test_short_frame_is_refused_before_the_first_transfer(self):
    tpu = Fake()
    with self.assertRaises(AssertionError): loop.run_loop(tpu, exe(IN, OUT), [bytes(8), bytes(8), bytes(7)], prog=bytes(16))
    self.assertEqual(tpu.log, [])
    self.assertFalse(self.hung.exists())

class TestRecover(unittest.TestCase):
  def test_a_chip_that_stays_silent_is_not_recovered(self):
    for e in (RuntimeError("no answer"), TimeoutError("poll scu_ctrl_3"), AssertionError("expected interrupt 0")):
      with self.subTest(type(e).__name__): self.assertFalse(recover.recover(mock.Mock(recover=mock.Mock(side_effect=e))))

if __name__ == "__main__":
  res = unittest.main(exit=False, verbosity=1).result
  print(f"{res.testsRun} tests, {len(res.failures) + len(res.errors)} failures")
  sys.exit(not res.wasSuccessful())
