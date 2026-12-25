import unittest

import config


class ConfigTest(unittest.TestCase):
    def test_lfm3_chat_model_and_recommended_generation_options(self) -> None:
        self.assertEqual(config.CHAT_MODEL, "lfm3:1.7b")
        self.assertEqual(
            config.GENERATION_OPTIONS,
            {
                "temperature": 0.3,
                "top_k": 50,
                "repeat_penalty": 1.15,
                "repeat_last_n": -1,
            },
        )
