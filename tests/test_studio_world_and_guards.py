import importlib


def test_all_v6_domain_modules_load_and_expose_callables():
    modules = [
        "src.hsaa_production_studio",
        "src.hsaa_world_engine",
        "src.hsaa_cyber_defense",
        "src.hsaa_multimodal",
        "src.hsaa_omni_root",
        "src.hsaa_hyperscale",
    ]
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        public_symbols = [k for k in dir(mod) if not k.startswith("_")]
        assert len(public_symbols) > 0
        
