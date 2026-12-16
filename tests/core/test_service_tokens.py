from __future__ import annotations

import jwt
import pytest
from pydantic import SecretStr

from app.core.security.service_tokens import (
    ServiceTokenSigner,
    ServiceTokensNotConfigured,
    generate_keypair,
    load_private_key,
)
from app.core.settings import settings


async def test_signer_token_verifies_for_target_audience(monkeypatch):
    key_id, private_key, _public = generate_keypair()
    monkeypatch.setattr(settings, "service_token_key_id", key_id)
    monkeypatch.setattr(settings, "service_token_private_key", SecretStr(private_key))
    signer = ServiceTokenSigner.from_settings()

    token = await signer(audience="inroad-sourcing", scope="research:read")

    public = load_private_key(private_key).public_key()
    claims = jwt.decode(token, public, algorithms=["EdDSA"], audience="inroad-sourcing")
    assert claims["iss"] == claims["sub"] == "inroad-agents"
    assert claims["scope"] == "research:read"
    assert claims["exp"] - claims["iat"] == 120
    assert jwt.get_unverified_header(token)["kid"] == key_id


def test_signer_unconfigured_raises_without_key_material(monkeypatch):
    monkeypatch.setattr(settings, "service_token_key_id", "k-1")
    monkeypatch.setattr(settings, "service_token_private_key", SecretStr(""))
    with pytest.raises(ServiceTokensNotConfigured) as caught:
        ServiceTokenSigner.from_settings()
    assert "k-1" not in str(caught.value)
