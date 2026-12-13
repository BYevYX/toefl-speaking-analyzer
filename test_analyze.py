import unittest
from unittest.mock import patch
import analyze as a
import numpy as np

class Checks(unittest.TestCase):
    def test_timing(self):
        r=a.timing([(2,4),(5,7)],10)
        self.assertEqual((r['wpm'],r['active_wpm'],r['pause_percent'],r['pauses_ge_1s']),(120,150,20,1))
        self.assertEqual(r['pauses_start_duration'],[[4,1]])
    def test_silence(self):
        self.assertEqual(a.vad(np.zeros(32000,dtype='<f4')),[])
        self.assertIsNone(a.pitch(np.zeros(32000)))
    def test_pitch(self):
        p=a.pitch(np.sin(2*np.pi*144*np.arange(a.S)/a.S))
        self.assertAlmostEqual(p[1],144,delta=3)
    def test_pairs(self):
        v=[(10+5*i,12+5*i) for i in range(14)]
        self.assertEqual(len(a.pairs(v)),7)
        self.assertFalse(a.pairs(v[:-1]))
    def test_interview(self):
        v=[(70+i*70,112+i*70) for i in range(4)]
        self.assertEqual(a.interview(v),v)
        self.assertFalse(a.interview(v[:-1]))
    def test_diff(self):
        self.assertEqual(a.compare("It's a test.","It’s test"),[['delete','a','']])
    def test_unreliable(self):
        with patch.object(a.Path,'exists',return_value=True),patch.object(a,'call',return_value=b'{"reliable":false,"score":70}'):
            self.assertEqual(a.pronounce('file','ref','prompt.wav')['status'],'unreliable')
    def test_no_speech(self):
        self.assertIn('status',a.timing([],0))
if __name__=='__main__': unittest.main()
