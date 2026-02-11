import hashlib
import json

def get_config_hash(config: dict) -> str:
    s = json.dumps(config, sort_keys=True)
    return hashlib.sha1(s.encode('utf-8')).hexdigest()