import random
import unittest
from unittest.mock import patch
from code.train.reward import episode_reward
from code.train.grpo import choose_instances, BUCKETS
from code.eval import evaluate as ev

class Checks(unittest.TestCase):
    def test_reward(self):
        args=dict(success=True,failure=False,score=1,steps=8,invalid_count=2,unparsed_count=1)
        base=episode_reward(**args).total
        self.assertAlmostEqual(base,1.27)
        self.assertAlmostEqual(base-episode_reward(**args,progress_weight=0).total,.5)
        self.assertAlmostEqual(episode_reward(**args,invalid_weight=0).total-base,.1)

    def test_retry(self):
        with patch.object(ev,"generate_text",side_effect=["bad","<action>read map</action>"]) as gen:
            result=ev.act(None,None,"prompt",["read map"],"cpu",allow_retry=False)
            self.assertEqual(gen.call_count,1)
            self.assertFalse(result[1])
        with patch.object(ev,"generate_text",side_effect=["bad","<action>read map</action>"]) as gen:
            with patch.object(ev,"repair_prompt",return_value="repair"):
                result=ev.act(None,None,"prompt",["read map"],"cpu")
            self.assertEqual(gen.call_count,2)
            self.assertEqual(result[0],"read map")
            self.assertEqual(result[3],1)

    def test_curriculum(self):
        buckets={key:[(key,i) for i in range(10)] for key in BUCKETS}
        expected=random.Random(1234).sample([r for key in BUCKETS for r in buckets[key]],8)
        for update in [1,100,250]:
            self.assertEqual(choose_instances(buckets,update,random.Random(1234),curriculum=False),expected)

if __name__=="__main__":
    unittest.main()
