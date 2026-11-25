import importlib.util
import unittest
import warnings
from unittest.mock import patch
from geo_pipeline import devices


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional model dependencies')
class TestDevices(unittest.TestCase):
    def setUp(self):
        self.saved = devices._mps_usable, devices._mps_bf16

    def tearDown(self):
        devices._mps_usable, devices._mps_bf16 = self.saved

    def test_names_are_validated_without_torch(self):
        for name in ('auto', 'cpu', 'mps', 'cuda', 'cuda:1', None):
            devices.check_device_name(name)
        for name in ('tpu', 'gpu', 'cuda:x'):
            with self.assertRaises(ValueError):
                devices.check_device_name(name)

    def test_crashing_mps_falls_back_to_cpu(self):
        import torch
        devices._mps_usable = False
        with patch.object(torch.cuda, 'is_available', return_value=False), \
             patch.object(torch.backends.mps, 'is_available', return_value=True), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.assertEqual(devices.resolve_device('auto'), 'cpu')
            with self.assertRaisesRegex(ValueError, 'torch==2.7.1'):
                devices.resolve_device('mps')
        self.assertTrue(any('Falling back to CPU' in str(w.message) for w in caught))

    def test_working_mps_is_chosen(self):
        import torch
        devices._mps_usable = True
        with patch.object(torch.cuda, 'is_available', return_value=False), \
             patch.object(torch.backends.mps, 'is_available', return_value=True):
            self.assertEqual(devices.resolve_device('auto'), 'mps')
            self.assertEqual(devices.resolve_device('cpu'), 'cpu')
        with patch.object(torch.cuda, 'is_available', return_value=False):
            with self.assertRaises(ValueError):
                devices.resolve_device('cuda')


class TestProbeAndDtype(unittest.TestCase):
    def setUp(self):
        self.saved = devices._mps_usable, devices._mps_bf16

    def tearDown(self):
        devices._mps_usable, devices._mps_bf16 = self.saved

    def test_probe_output(self):
        self.assertEqual(devices.parse_mps_probe('MPS_OK\nBF16_OK\n'), (True, True))
        self.assertEqual(devices.parse_mps_probe('MPS_OK\n'), (True, False))  # bfloat16 raised or crashed
        self.assertEqual(devices.parse_mps_probe(''), (False, False))      # float32/float16 crashed
        self.assertEqual(devices.parse_mps_probe('BF16_OK\n'), (False, False))

    def test_probe_reports_float16_before_trying_bfloat16(self):
        probe = devices._MPS_PROBE
        self.assertLess(probe.index('exercise(torch.float16)'), probe.index("print('MPS_OK'"))
        self.assertLess(probe.index("print('MPS_OK'"), probe.index('exercise(torch.bfloat16)'))
        self.assertIn('flush=True', probe)

    def test_bfloat16_check_does_not_probe_an_unusable_mps(self):
        devices._mps_usable, devices._mps_bf16 = False, None
        with patch.object(devices.subprocess, 'run', side_effect=AssertionError('probe must not run')):
            self.assertFalse(devices.mps_bf16_usable())

    def test_skip_probe_trusts_both(self):
        devices._mps_usable = devices._mps_bf16 = None
        with patch.dict('os.environ', {'GEO_PIPELINE_SKIP_MPS_PROBE': '1'}), \
             patch.object(devices.subprocess, 'run', side_effect=AssertionError('probe must not run')):
            self.assertTrue(devices.mps_usable())
            self.assertTrue(devices.mps_bf16_usable())

    def test_dtype_rules(self):
        self.assertEqual(devices.resolve_dtype('mps', 'auto'), 'float16')
        self.assertEqual(devices.resolve_dtype('mps', None), 'float16')
        self.assertEqual(devices.resolve_dtype('mps', 'float32'), 'float32')
        self.assertEqual(devices.resolve_dtype('cpu', 'auto'), 'float32')
        self.assertEqual(devices.resolve_dtype('cpu', 'bfloat16'), 'bfloat16')
        with self.assertWarnsRegex(UserWarning, 'float16'):
            self.assertEqual(devices.resolve_dtype('mps', 'bfloat16'), 'float16')
        with patch.object(devices, '_cuda_native_bf16', return_value=False):
            self.assertEqual(devices.resolve_dtype('cuda:1', 'auto'), 'float16')
        with patch.object(devices, '_cuda_native_bf16', return_value=True):
            self.assertEqual(devices.resolve_dtype('cuda', 'auto'), 'bfloat16')
        with self.assertRaises(ValueError):
            devices.resolve_dtype('cpu', 'int8')
