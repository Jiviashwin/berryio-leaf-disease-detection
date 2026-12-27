# Using your own model

The backend loads the first `.pth` or `.pt` file in `backend/models/` (alphabetical order) that fits a supported model. Without one, `/api/predict` returns a 503 error instead of guessing.

## Supported models

The file must be a PyTorch **state dict**:

```python
torch.save(model.state_dict(), "my_model.pth")
```

It must match one of these, both defined in `model_runner.py`:

- EfficientNet-B0 with a 3-class output layer
- The custom BerryNet architecture (`ColabBerryIo`)

TorchScript, ONNX, Keras and whole pickled models are not supported.

## Class order

The outputs must be in this order (`COLAB_3_CLASSES`):

1. Disease Free leaves
2. Leaf Rust
3. Leaf spot

## Input

Photos are resized to 224 x 224 and normalised with the ImageNet mean and standard deviation. Train with the same steps.

Remove the old weights file or give yours an earlier name, then restart the backend. The About screen shows which model is loaded.
