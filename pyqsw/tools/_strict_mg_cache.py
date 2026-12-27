"""Strict-MG runtime cache compatibility module (deprecated/N/A in pyqsw)."""
def _unsupported(*_args, **_kwargs):
    raise NotImplementedError(
        "strict-MG cache is deprecated/N/A in pyqsw")
strict_mg_cache_path = _unsupported
inspect_strict_mg_cache = _unsupported
load_strict_mg_cache = _unsupported
save_strict_mg_cache = _unsupported
strict_mg_backend_assets = _unsupported
STRICT_MG_CACHE_IDENTITY_SCHEMA = "pyqsw.strict-mg-cache-identity/v1"
STRICT_MG_CACHE_FORMAT = "pyqsw.strict-runtime-cache"
__all__=["strict_mg_cache_path","inspect_strict_mg_cache","load_strict_mg_cache",
         "save_strict_mg_cache","strict_mg_backend_assets",
         "STRICT_MG_CACHE_IDENTITY_SCHEMA","STRICT_MG_CACHE_FORMAT"]
