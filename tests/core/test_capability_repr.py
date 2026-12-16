"""arq logs a job's arguments, so a capability must not show in its repr."""

import pickle

from arq.utils import args_to_string

from app.core.security.capability import Capability

SECRET = "s3cret-capability-token-value-abcdefghij"


def test_capability_is_usable_but_never_printed() -> None:
    queued = pickle.loads(pickle.dumps(Capability.wrap(SECRET)))  # noqa: S301 - our own bytes
    assert queued == SECRET
    assert SECRET[:8] not in args_to_string(("user-id", queued), {})


def test_no_capability_stays_none() -> None:
    assert Capability.wrap(None) is None
