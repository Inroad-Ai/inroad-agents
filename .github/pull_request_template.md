## Target branch

- [ ] This pull request targets `staging` (all normal work)
- [ ] This is a release pull request from `staging` into `main` (maintainers only)

## What & Why

<!-- What changed and why? -->

## Related Issue / Task

<!-- Example: Closes #123 -->

## Changes

<!-- List the important changes made in this PR. -->

- 

## How was this implemented?

<!--
Briefly explain the important technical decisions.
Mention any new agent, connector, API, database model or significant change to a flow.
-->


## Checklist

- [ ] `ruff check . && ruff format --check . && mypy app tests && pytest` all pass
- [ ] Any table change is a new file in `alembic/versions/`, not a manual DB change
- [ ] Every query on user data filters by `user_id`
- [ ] Nothing is sent or changed for a person without their approval
- [ ] No `.env`, secret, or credential staged
- [ ] No leftover `print()` statements

## Notes

<!-- Anything important for reviewers. -->
