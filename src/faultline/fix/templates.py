"""One libcst rewrite per fixable rule. Each returns the new module code, or None when the code at
the finding's line doesn't have the exact shape the template handles (then nothing is changed)."""

from __future__ import annotations

from collections.abc import Callable

import libcst as cst
from libcst.helpers import get_full_name_for_node
from libcst.metadata import MetadataWrapper, PositionProvider

Template = Callable[[str, int], str | None]


def _code(node: cst.CSTNode) -> str:
    return cst.Module([]).code_for_node(node)


def _kw(call: cst.Call, name: str) -> cst.Arg | None:
    return next((a for a in call.args if a.keyword is not None and a.keyword.value == name), None)


def _positional(call: cst.Call) -> list[cst.Arg]:
    return [a for a in call.args if a.keyword is None and a.star == ""]


def _set_kw(call: cst.Call, name: str, value: str) -> cst.Call:
    expr = cst.parse_expression(value)
    eq = cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace(""))
    existing = _kw(call, name)
    args = [a.with_changes(value=expr) if a is existing else a for a in call.args]
    if existing is None:
        args = [a.with_changes(comma=cst.MaybeSentinel.DEFAULT) for a in args]
        args.append(cst.Arg(value=expr, keyword=cst.Name(name), equal=eq))
    return call.with_changes(args=args)


def _drop_kw(call: cst.Call, name: str) -> cst.Call:
    existing = _kw(call, name)
    args = [a for a in call.args if a is not existing]
    if args:
        args[-1] = args[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)
    return call.with_changes(args=args)


def _kw_is(call: cst.Call, name: str, literal: str) -> bool:
    kw = _kw(call, name)
    return kw is not None and _code(kw.value) == literal


Edit = Callable[[cst.Call], cst.Call | None]


class _CallAt(cst.CSTTransformer):
    """Rewrite the first call on `line` whose dotted name ends with one of `names`."""

    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, line: int, names: tuple[str, ...], edit: Edit) -> None:
        super().__init__()
        self.line, self.names, self.edit, self.done = line, names, edit, False

    def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.BaseExpression:
        if self.done:
            return updated_node
        pos = self.get_metadata(PositionProvider, original_node)
        name = get_full_name_for_node(original_node.func) or ""
        if pos.start.line <= self.line <= pos.end.line and name.split(".")[-1] in self.names:
            new = self.edit(updated_node)
            if new is not None:
                self.done = True
                return new
        return updated_node


def _edit_call(code: str, line: int, names: tuple[str, ...], edit: Edit) -> str | None:
    try:
        wrapper = MetadataWrapper(cst.parse_module(code))
    except cst.ParserSyntaxError:
        return None
    tx = _CallAt(line, names, edit)
    new = wrapper.visit(tx)
    return new.code if tx.done and new.code != code else None


# ---- data-pipeline fit ---------------------------------------------------------------------------
def add_stratify(code: str, line: int) -> str | None:
    """train_test_split(X, y, ...) -> train_test_split(X, y, ..., stratify=y)."""

    def edit(call: cst.Call) -> cst.Call | None:
        pos = _positional(call)
        if len(pos) < 2 or _kw(call, "stratify") is not None or _kw(call, "shuffle") is not None:
            return None
        return _set_kw(call, "stratify", _code(pos[1].value))

    return _edit_call(code, line, ("train_test_split",), edit)


def keep_time_order(code: str, line: int) -> str | None:
    """train_test_split(...) on time-ordered rows -> shuffle=False (the last rows are the test set)."""

    def edit(call: cst.Call) -> cst.Call | None:
        if _kw(call, "stratify") is not None:
            return None  # stratify needs shuffling: a human decides how to validate
        return _set_kw(call, "shuffle", "False")

    return _edit_call(code, line, ("train_test_split",), edit)


# ---- insecure defaults -----------------------------------------------------------------------------
HTTP_CALLS = ("get", "post", "put", "delete", "head", "patch", "request", "Session", "Client")


def tls_verify_on(code: str, line: int) -> str | None:
    def edit(call: cst.Call) -> cst.Call | None:
        return _drop_kw(call, "verify") if _kw_is(call, "verify", "False") else None

    return _edit_call(code, line, HTTP_CALLS, edit)


def no_remote_code(code: str, line: int) -> str | None:
    def edit(call: cst.Call) -> cst.Call | None:
        if not _kw_is(call, "trust_remote_code", "True"):
            return None
        return _set_kw(call, "trust_remote_code", "False")

    return _edit_call(code, line, ("from_pretrained", "load_dataset", "pipeline", "load"), edit)


def yaml_safe_load(code: str, line: int) -> str | None:
    def edit(call: cst.Call) -> cst.Call | None:
        name = get_full_name_for_node(call.func) or ""
        if name not in ("yaml.load", "yaml.unsafe_load") or not _positional(call):
            return None
        first = _positional(call)[0].with_changes(comma=cst.MaybeSentinel.DEFAULT)
        return call.with_changes(func=cst.parse_expression("yaml.safe_load"), args=[first])

    return _edit_call(code, line, ("load", "unsafe_load"), edit)


def torch_weights_only(code: str, line: int) -> str | None:
    def edit(call: cst.Call) -> cst.Call | None:
        if (get_full_name_for_node(call.func) or "") != "torch.load":
            return None
        return _set_kw(call, "weights_only", "True")

    return _edit_call(code, line, ("load",), edit)


# ---- leakage: fit the transform after the split ------------------------------------------------------
def _assign(stmt: cst.BaseStatement) -> cst.Assign | None:
    if isinstance(stmt, cst.SimpleStatementLine) and len(stmt.body) == 1:
        inner = stmt.body[0]
        return inner if isinstance(inner, cst.Assign) else None
    return None


def _inline_fit_transform(stmt: cst.BaseStatement) -> tuple[str, str] | None:
    """`X = T(...).fit_transform(X)` -> ("X", "T(...)")."""
    assign = _assign(stmt)
    if assign is None or len(assign.targets) != 1:
        return None
    target, call = assign.targets[0].target, assign.value
    if not (isinstance(target, cst.Name) and isinstance(call, cst.Call)):
        return None
    func = call.func
    if not (isinstance(func, cst.Attribute) and func.attr.value == "fit_transform"):
        return None
    if not isinstance(func.value, cst.Call):
        return None
    args = _positional(call)
    if len(call.args) != 1 or len(args) != 1 or _code(args[0].value) != target.value:
        return None
    return target.value, _code(func.value)


def _split_outputs(stmt: cst.BaseStatement, name: str) -> tuple[str, str] | None:
    """`a, b, ... = train_test_split(name, ...)` -> ("a", "b")."""
    assign = _assign(stmt)
    if assign is None or not isinstance(assign.value, cst.Call):
        return None
    call = assign.value
    if not (get_full_name_for_node(call.func) or "").endswith("train_test_split"):
        return None
    pos = _positional(call)
    target = assign.targets[0].target
    if not pos or _code(pos[0].value) != name or not isinstance(target, cst.Tuple):
        return None
    if len(target.elements) < 2:
        return None
    first, second = target.elements[0].value, target.elements[1].value
    if not (isinstance(first, cst.Name) and isinstance(second, cst.Name)):
        return None
    return first.value, second.value


class _MoveFit(cst.CSTTransformer):
    """X = T(...).fit_transform(X)            a, b, c, d = train_test_split(X, y)
    a, b, c, d = train_test_split(X, y) ->    _fl_prep = T(...)
                                              a = _fl_prep.fit_transform(a)
                                              b = _fl_prep.transform(b)
    Only when both statements are top-level and nothing reads X in between."""

    METADATA_DEPENDENCIES = (PositionProvider,)

    def __init__(self, line: int) -> None:
        super().__init__()
        self.line, self.done = line, False

    def leave_Module(self, original_node: cst.Module, updated_node: cst.Module) -> cst.Module:
        original, body = list(original_node.body), list(updated_node.body)
        fit_i, name, ctor = None, "", ""
        for i, stmt in enumerate(original):
            pos = self.get_metadata(PositionProvider, stmt)
            parsed = _inline_fit_transform(stmt)
            if pos.start.line <= self.line <= pos.end.line and parsed is not None:
                fit_i, (name, ctor) = i, parsed
        if fit_i is None:
            return updated_node
        for j in range(fit_i + 1, len(original)):
            outs = _split_outputs(original[j], name)
            if outs is None:
                if name in _code(original[j]):
                    return updated_node  # X is read before the split: moving the fit would change it
                continue
            train, test = outs
            new = [
                cst.parse_statement(f"_fl_prep = {ctor}\n"),
                cst.parse_statement(f"{train} = _fl_prep.fit_transform({train})\n"),
                cst.parse_statement(f"{test} = _fl_prep.transform({test})\n"),
            ]
            self.done = True
            return updated_node.with_changes(
                body=[*body[:fit_i], *body[fit_i + 1 : j + 1], *new, *body[j + 1 :]]
            )
        return updated_node


def fit_after_split(code: str, line: int) -> str | None:
    try:
        wrapper = MetadataWrapper(cst.parse_module(code))
    except cst.ParserSyntaxError:
        return None
    tx = _MoveFit(line)
    new = wrapper.visit(tx)
    return new.code if tx.done else None


# rule id (or prefix) -> (template, what the patch does)
TEMPLATES: dict[str, tuple[Template, str]] = {
    "fit.stratify.missing": (add_stratify, "Pass stratify=<labels> so both sides keep the class balance."),
    "fit.temporal.random_split": (
        keep_time_order,
        (
            "Split without shuffling so the test set is the latest rows. Sort by the time column first if "
            "the frame isn't already in time order."
        ),
    ),
    "leakage.preprocessing_before_split": (
        fit_after_split,
        "Fit the transform on the training side only and apply it to the held-out side.",
    ),
    "transport.verify_false": (tls_verify_on, "Remove verify=False so TLS certificates are checked again."),
    "supply_chain.trust_remote_code": (
        no_remote_code,
        "Set trust_remote_code=False so no repository code runs on load.",
    ),
    "deserialization.yaml": (yaml_safe_load, "Use yaml.safe_load, which cannot construct arbitrary objects."),
    "deserialization.torch": (
        torch_weights_only,
        "Load tensors only (weights_only=True), not pickled objects.",
    ),
}


def template_for(rule_id: str) -> tuple[Template, str] | None:
    if rule_id in TEMPLATES:
        return TEMPLATES[rule_id]
    return next((v for k, v in TEMPLATES.items() if rule_id.startswith(k)), None)
