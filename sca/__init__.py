"""speechcodec-arena — benchmark neural speech codecs on the same audio."""
from .registry import register_codec, get_codec, list_codecs

__version__ = "0.0.1"
__all__ = ["register_codec", "get_codec", "list_codecs"]
