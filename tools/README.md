# Compatibility entry points

`sync_model_library.py` delegates to the model-library artifact verifier. It requires local delivery files and does not fetch training assets automatically. Server-specific historical download helpers are local-only and excluded from Git. Training entry points live in `model_library/sourcecode/`.
