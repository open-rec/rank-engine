# OpenRec Rank Engine v0.2.8

- Add a CPU serving image for the starter workspace. Keep the separate CUDA and nvForest image for GPU deployments.
- Allow Compose to select the Dockerfile, serving image and model device.
- Install the CPU build of PyTorch in CI and check the installed runtime before testing.

## Upgrade and rollback

For a GPU deployment use the matching GPU image and expose the device to Docker. The scoring API and stored model formats are unchanged. To roll back, restore the previous image with the same model directory and metadata settings.
