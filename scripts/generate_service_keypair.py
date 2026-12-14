"""Print a fresh A-03 keypair for this service. Writes nothing: paste the
private key into this repo's .env, and append the public entry to
SERVICE_AUTH_TRUSTED_ISSUERS in inroad-api, inroad-sourcing and
inroad-intelligence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.security.service_tokens import generate_keypair  # noqa: E402


def main() -> None:
    key_id, private_key, public_key = generate_keypair()
    print("# inroad-agents/.env")
    print(f"SERVICE_TOKEN_KEY_ID={key_id}")
    print(f"SERVICE_TOKEN_PRIVATE_KEY={private_key}")
    print()
    print("# inroad-api, inroad-sourcing, inroad-intelligence .env:")
    print("# append this entry to SERVICE_AUTH_TRUSTED_ISSUERS")
    entry = {"issuer": "inroad-agents", "subjects": ["inroad-agents"]}
    print(json.dumps({**entry, "keys": {key_id: public_key}}))


if __name__ == "__main__":
    main()
