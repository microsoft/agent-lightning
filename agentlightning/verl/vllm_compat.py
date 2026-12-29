# Copyright (c) Microsoft. All rights reserved.

"""Runtime compatibility shims for the verl <-> vLLM version matrix."""

from __future__ import annotations

import inspect
import logging
from importlib import import_module

__all__ = ["apply_vllm_compat_patches"]

logger = logging.getLogger(__name__)


def apply_vllm_compat_patches() -> None:
    """Apply all known verl <-> vLLM compatibility shims (idempotent)."""
    _patch_make_request_output_pooling_output()
    _patch_tool_parser_plugin()


def _patch_tool_parser_plugin() -> None:
    # VERL's embedded server skips the plugin import performed by `vllm serve`.
    try:
        from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer
    except ImportError:
        return

    current = vLLMHttpServer.run_server
    if getattr(current, "_agl_vllm_compat", False):
        return

    async def run_server(self, args, *positional, **kwargs):
        plugin = getattr(args, "tool_parser_plugin", None)
        if plugin:
            try:
                parsers = import_module("vllm.tool_parsers")
            except ModuleNotFoundError as exc:
                if exc.name != "vllm.tool_parsers":
                    raise
                # vLLM 0.12 exposes the registry under the OpenAI entrypoint.
                parsers = import_module("vllm.entrypoints.openai.tool_parsers")
            parsers.ToolParserManager.import_tool_parser(plugin)
        return await current(self, args, *positional, **kwargs)

    run_server._agl_vllm_compat = True  # pyright: ignore[reportFunctionMemberAccess]
    vLLMHttpServer.run_server = run_server
    logger.info("Applied VERL compat shim for custom vLLM tool parser plugins")


def _patch_make_request_output_pooling_output() -> None:
    # verl's abort paths pass a `pooling_output` kwarg that only exists on
    # vLLM >= 0.9; on older vLLM the resulting TypeError is swallowed and
    # aborts silently do nothing. Drop the kwarg when the signature lacks it.
    try:
        from vllm.v1.engine.output_processor import RequestState  # pyright: ignore[reportMissingImports]
    except ImportError:
        return

    current = RequestState.make_request_output
    if getattr(current, "_agl_vllm_compat", False):
        return
    if "pooling_output" in inspect.signature(current).parameters:
        return

    def make_request_output(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs.pop("pooling_output", None)
        return current(self, *args, **kwargs)

    make_request_output._agl_vllm_compat = True  # type: ignore[attr-defined]
    RequestState.make_request_output = make_request_output
    logger.info("Applied vLLM < 0.9 compat shim for RequestState.make_request_output")
