def split_train_test_set(item_names, config):
    def select(field):
        prefixes = config.get(field, [])
        if not isinstance(prefixes, (list, tuple)):
            raise ValueError(field)
        selected = set()
        for prefix in prefixes:
            if not isinstance(prefix, str) or not prefix.rstrip('#').strip():
                raise ValueError(field)
            key = prefix.rstrip('#')
            matches = {name for name in item_names if name == key or name.startswith(key + '#')}
            if not matches:
                raise ValueError(f"Unknown {field} selector: {prefix}")
            selected.update(matches)
        return selected

    test = select("test_prefixes")
    valid = select("valid_prefixes")
    if test & valid:
        raise ValueError("Overlapping validation and test items")
    return ([x for x in item_names if x not in test and x not in valid],
            [x for x in item_names if x in test],
            [x for x in item_names if x in valid])
