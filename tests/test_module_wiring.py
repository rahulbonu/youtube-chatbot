"""Can every function actually see the names it uses?

Importing a module proves almost nothing. Python resolves a global name
when the line runs, not when the module loads, so a function can reference
something its module never imported and the module will still import
perfectly. The error appears only when that line is reached, in
production, on a code path no test happens to cover.

This is not hypothetical. Splitting the engine into a package left 27
names unreachable this way across five modules. Every module imported,
101 tests passed, and the retrieval eval was unchanged - because the unit
tests cover pure functions and the eval calls the scoring helpers
directly, so neither ever called ask_question or generate_summary. Both
were broken, including on the deployed site.

The check below walks each function's compiled bytecode, collects the
names it loads as globals, and asserts its module can see all of them.
It needs no API keys and runs in milliseconds.
"""

import builtins
import dis
import importlib
import pkgutil
import types

import pytest

import ytchat


def _global_loads(code) -> set:
    """Names a code object looks up as globals, including nested functions."""
    names = {i.argval for i in dis.get_instructions(code)
             if i.opname == "LOAD_GLOBAL"}

    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _global_loads(const)

    return names


def _modules():
    for info in pkgutil.iter_modules(ytchat.__path__):
        yield info.name, importlib.import_module(f"ytchat.{info.name}")


def _functions(module):
    """Every function defined in this module, including methods."""
    for attr, obj in vars(module).items():
        if isinstance(obj, types.FunctionType) and obj.__module__ == module.__name__:
            yield attr, obj
        elif isinstance(obj, type) and obj.__module__ == module.__name__:
            for name, member in vars(obj).items():
                if isinstance(member, types.FunctionType):
                    yield f"{attr}.{name}", member


BUILTINS = set(dir(builtins))


@pytest.mark.parametrize("name,module",
                         list(_modules()),
                         ids=lambda v: v if isinstance(v, str) else "")
def test_every_global_name_resolves(name, module):
    visible = set(vars(module)) | BUILTINS
    missing = {}

    for func_name, func in _functions(module):
        unreachable = _global_loads(func.__code__) - visible
        if unreachable:
            missing[func_name] = sorted(unreachable)

    assert not missing, (
        f"ytchat/{name}.py uses names it cannot see at runtime. "
        f"The module imports fine; these fail only when the function runs: "
        + "; ".join(f"{fn}() -> {', '.join(names)}"
                    for fn, names in sorted(missing.items()))
    )


def test_the_package_exports_what_it_promises():
    """Everything in __all__ is actually importable from the package."""
    missing = [n for n in ytchat.__all__ if not hasattr(ytchat, n)]
    assert not missing, f"__all__ names nothing provides: {missing}"


def test_the_compatibility_shim_still_covers_its_callers():
    """main.py, eval/ and the tests import from youtube_chatbot, not ytchat.

    The shim exists so the split did not ripple through the rest of the
    repository. If it stops re-exporting something, those imports break.
    """
    import youtube_chatbot

    required = [
        # used by main.py
        "ALLOW_SERVER_KEYS", "GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY",
        "SUPADATA_API_KEY", "ask_question", "extract_video_id",
        "generate_summary", "get_job_status", "list_gemini_models",
        "needs_processing", "resolve_keys", "start_load_job", "validate_keys",
        # used by eval/
        "DEFAULT_PARAMS", "RetrievalParams", "build_search_query",
        "combine_scores", "is_global_question", "overview_indices",
        "plan_segments", "score_chunks", "select_indices",
        "_estimate_tokens", "_lexical_scores",
    ]

    missing = [n for n in required if not hasattr(youtube_chatbot, n)]
    assert not missing, f"the shim no longer re-exports: {missing}"
