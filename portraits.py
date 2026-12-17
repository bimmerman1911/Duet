def available(path):
    """JSON is published last, once the image is complete."""
    key = path.stem
    return (len(key) == 32 and key.isalnum()
            and path.with_suffix('.json').is_file()
            and path.with_suffix('.jpg').is_file()
            and not path.with_suffix('.skip').exists())
