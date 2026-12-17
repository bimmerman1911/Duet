import json
from safety import VERSION

def screened(path):
    try:
        record=json.loads(path.with_suffix('.json').read_text())
        return isinstance(record,dict) and record.get('screen')==VERSION
    except (OSError,ValueError):
        return False

def available(path):
    """JSON is published last, once the image is complete."""
    key = path.stem
    return (len(key) == 32 and key.isalnum()
            and screened(path)
            and path.with_suffix('.jpg').is_file()
            and not path.with_suffix('.skip').exists())
