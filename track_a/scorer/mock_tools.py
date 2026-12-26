"""Tool pool switch. Everything imports tools and mocks from here.

TRACKA_POOL=v0 (default): the 23-tool pool aligned with FDB-v3 (mocks_v0.py, tools/).
TRACKA_POOL=v2: the 62-tool pool with stateful mocks and richer searches (pool_v2/).
TRACKA_POOL=v1: the 58-tool pool (pool_v1/mocks.py, pool_v1/tools/); every scenario exposes all tools, and
scenarios carry user_context (shown to the model) and world (hidden state for the mocks).
Set the variable before running anything, e.g. `TRACKA_POOL=v1 python score.py ...`.
"""
import os

POOL = os.environ.get("TRACKA_POOL", "v0")
if POOL == "v1":
    from pool_v1.mocks import (DOMAIN_TOOLSETS, FUNCTIONS, LATENCY_PROFILES, PROTOCOL, TOOLS,  # noqa: F401
                               MockToolServer, domain_tools, set_world, to_function_schema, user_context)
elif POOL == "v2":
    from pool_v2.mocks import (DOMAIN_TOOLSETS, FUNCTIONS, LATENCY_PROFILES, PROTOCOL, TOOLS,  # noqa: F401
                               MockToolServer, domain_tools, set_world, state_diff, state_view, to_function_schema,
                               user_context)
elif POOL == "v0":
    from mocks_v0 import (DOMAIN_TOOLSETS, FUNCTIONS, LATENCY_PROFILES, PROTOCOL, TOOLS,  # noqa: F401
                          MockToolServer, domain_tools, set_world, to_function_schema)

    def user_context():
        return {}
else:
    raise ValueError(f"TRACKA_POOL must be v0, v1 or v2, got {POOL!r}")
