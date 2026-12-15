from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("unet-inference-client")
except PackageNotFoundError:
    __version__ = "unknown"
