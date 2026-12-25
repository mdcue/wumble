def merge_config(defaults, overrides):
    defaults.update(overrides)
    return defaults
