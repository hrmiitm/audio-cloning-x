import unittest

import numpy as np

from bins.file_inference import convert_offline_array


class OfflineFileTests(unittest.TestCase):
    sample_rate = 16000
    hop = 1280

    def test_single_window_through_thirty_seconds(self):
        for count in (self.hop + 1, 30 * self.sample_rate - 1, 30 * self.sample_rate):
            with self.subTest(count=count):
                audio = np.ones(count, dtype=np.float32)
                windows = []

                def convert(window):
                    windows.append(len(window))
                    return window

                result = convert_offline_array(convert, audio, self.sample_rate, self.hop)
                self.assertEqual(windows, [count + (-count % self.hop)])
                np.testing.assert_array_equal(result, audio)

    def test_long_file_blends_across_the_quietest_hops(self):
        cut = 18 * self.sample_rate
        audio = np.ones(30 * self.sample_rate + 1, dtype=np.float32)
        audio[cut - self.hop:cut + self.hop] = 0
        windows = []
        progress = []

        def convert(window):
            windows.append(len(window))
            return np.full_like(window, len(windows) - 1)

        result = convert_offline_array(convert, audio, self.sample_rate, self.hop, progress.append)
        self.assertEqual(len(windows), 2)
        self.assertTrue(all(n % self.hop == 0 and n <= 30 * self.sample_rate for n in windows))
        self.assertEqual(progress, [cut / len(audio), 1.0])
        self.assertEqual(len(result), len(audio))
        start = cut - self.hop // 2
        end = start + self.hop
        self.assertTrue(np.all(result[:start] == 0))
        self.assertTrue(np.all(result[end:] == 1))
        self.assertTrue(np.all(np.diff(result[start:end]) > 0))

    def test_long_file_keeps_sample_positions_through_multiple_joins(self):
        audio = np.random.default_rng(42).uniform(-1, 1, 66 * self.sample_rate + 137).astype(np.float32)
        result = convert_offline_array(lambda window: window, audio, self.sample_rate, self.hop)
        np.testing.assert_allclose(result, audio, rtol=1e-6, atol=1e-7)
