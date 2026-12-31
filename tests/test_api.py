import unittest

from fastapi.testclient import TestClient

from backend.api import create_app

from ml.predictor import PredictionResult


class MockPredictor:

    def predict(self, features):

        return PredictionResult(

            predicted_execution_time_ms=100.0,

            inference_time_ms=1.0,

            model_name="MockModel",

            model_version="test-version",

            data_source="simulated",

            prediction_clipped=False
        )

    def get_model_info(self):

        return {

            "model_name": "MockModel",

            "model_version": "test-version",

            "data_source": "simulated"
        }


class TestAPI(unittest.TestCase):

    def setUp(self):

        app = create_app(
            predictor_factory=MockPredictor
        )

        self.client = TestClient(app)

        self.client.__enter__()

        self.addCleanup(
            self.client.__exit__,
            None,
            None,
            None
        )

        self.payload = {

            "prompt_length": 90,

            "prompt_word_count": 15,

            "document_count": 20,

            "document_size_kb": 1500.0,

            "available_tools": 3,

            "task_type": "analysis",

            "model_name": "simulated_medium"
        }

    def test_root(self):

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)

    def test_health(self):

        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)

        self.assertTrue(
            response.json()["model_loaded"]
        )

    def test_model_info(self):

        response = self.client.get("/model/info")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["model_name"],
            "MockModel"
        )

    def test_valid_prediction(self):

        response = self.client.post(
            "/predict",
            json=self.payload
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(

            response.json()[
                "predicted_execution_time_ms"
            ],

            100.0
        )

    def test_negative_document_count(self):

        self.payload["document_count"] = -10

        response = self.client.post(
            "/predict",
            json=self.payload
        )

        self.assertEqual(response.status_code, 422)

    def test_missing_feature(self):

        del self.payload["model_name"]

        response = self.client.post(
            "/predict",
            json=self.payload
        )

        self.assertEqual(response.status_code, 422)

    def test_invalid_task_type(self):

        self.payload["task_type"] = "unknown"

        response = self.client.post(
            "/predict",
            json=self.payload
        )

        self.assertEqual(response.status_code, 422)

    def test_invalid_model_name(self):

        self.payload["model_name"] = "unknown"

        response = self.client.post(
            "/predict",
            json=self.payload
        )

        self.assertEqual(response.status_code, 422)

    def test_invalid_prompt(self):

        self.payload["prompt_word_count"] = 200

        response = self.client.post(
            "/predict",
            json=self.payload
        )

        self.assertEqual(response.status_code, 422)

    def test_unexpected_feature(self):

        self.payload["actual_retries"] = 2

        response = self.client.post(
            "/predict",
            json=self.payload
        )

        self.assertEqual(response.status_code, 422)

    def test_unknown_endpoint(self):

        response = self.client.get("/unknown")

        self.assertEqual(response.status_code, 404)

    def test_invalid_method(self):

        response = self.client.get("/predict")

        self.assertEqual(response.status_code, 405)

    def test_swagger_documentation(self):

        response = self.client.get("/docs")

        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":

    unittest.main()