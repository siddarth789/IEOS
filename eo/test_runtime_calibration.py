import numpy as np

from eo.run_system import load_pipeline
from eo.models import softmax


pipeline = load_pipeline()

assert np.isclose(pipeline.T, 0.55)

batch = np.zeros(
    (2, pipeline.tile, pipeline.tile, 3),
    dtype=np.uint8
)

logits = pipeline.cls.predict(
    batch.astype("float32"),
    verbose=0
)

expected = softmax(
    logits,
    temperature=0.55
)

actual = pipeline.classify(batch)

np.testing.assert_allclose(
    actual,
    expected,
    rtol=1e-6,
    atol=1e-7
)

assert np.all(np.isfinite(actual))
assert np.all(actual >= 0)
assert np.all(actual <= 1)

assert np.allclose(
    actual.sum(axis=1),
    1.0,
    atol=1e-6
)

print("\nCALIBRATION TEST RESULTS")
print("------------------------")
print("Temperature:", pipeline.T)
print("Class order:", pipeline.classes)
print("Expected probabilities:", expected)
print("Runtime probabilities:", actual)
print("Probability sum:", actual.sum(axis=1))
print("Calibration applied exactly once: PASSED")
print("RUNTIME CALIBRATION TEST: PASSED")