from importlib import import_module
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

app = import_module("3_app")


class HandTests(unittest.TestCase):
    def test_input_order_matches_training_data(self):
        hand = [SimpleNamespace(x=i / 100, y=i / 50) for i in range(21)]
        model = Mock()
        model.predict.return_value = ["G"]
        result = app.predict_letter(model, hand)
        self.assertEqual(result[0], "G")
        features = model.predict.call_args.args[0]
        self.assertEqual(features.shape, (1, 42))
        np.testing.assert_allclose(features[0, :6], [0, 0, .01, .02, .02, .04])
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(app.render(frame, result).shape, (302, 320, 3))
        self.assertGreater(frame.max(), 0)

    def test_invalid_coordinates_skip_prediction(self):
        model = Mock()
        self.assertIsNone(app.predict_letter(model, []))
        self.assertIsNone(app.predict_letter(model, [SimpleNamespace(x=np.nan, y=0)] * 21))
        model.predict.assert_not_called()

    def test_camera_is_released_if_unavailable(self):
        with patch.object(app.cv2, "VideoCapture") as open_camera, patch.object(app.cv2, "destroyAllWindows"):
            camera = open_camera.return_value
            camera.isOpened.return_value = False
            with self.assertRaisesRegex(RuntimeError, "camera 0"):
                app.run_camera(Mock(), Mock())
            camera.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
