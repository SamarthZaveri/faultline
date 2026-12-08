from helpers import py

from faultline.contract import DatasetProfile
from faultline.detectors import DETECTORS, run_detectors, with_profiles
from faultline.fix.fixer import has_template, propose
from faultline.fix.templates import (
    add_stratify,
    fit_after_split,
    keep_time_order,
    no_remote_code,
    tls_verify_on,
    torch_weights_only,
    yaml_safe_load,
)

LEAKY = """import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("orders.csv")
X, y = df.drop(columns=["label"]), df["label"]
X = StandardScaler().fit_transform(X)  # scale
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)
model = LogisticRegression().fit(X_tr, y_tr)
print(model.score(X_te, y_te))
"""


def test_add_stratify_keeps_everything_else() -> None:
    code = "a, b, c, d = train_test_split(X, y, test_size=0.2)  # split\n"
    assert (
        add_stratify(code, 1) == "a, b, c, d = train_test_split(X, y, test_size=0.2, stratify=y)  # split\n"
    )
    assert add_stratify("a, b = train_test_split(X)\n", 1) is None  # no labels to stratify by
    assert add_stratify("a, b, c, d = train_test_split(X, y, stratify=y)\n", 1) is None


def test_keep_time_order() -> None:
    assert keep_time_order("a, b = train_test_split(df, test_size=0.2)\n", 1) == (
        "a, b = train_test_split(df, test_size=0.2, shuffle=False)\n"
    )
    assert keep_time_order("a, b = train_test_split(df, stratify=y)\n", 1) is None


def test_insecure_default_templates() -> None:
    assert tls_verify_on("r = requests.get(url, verify=False, timeout=5)\n", 1) == (
        "r = requests.get(url, timeout=5)\n"
    )
    assert tls_verify_on("r = requests.get(url, verify=ca)\n", 1) is None
    assert no_remote_code("m = AutoModel.from_pretrained(name, trust_remote_code=True)\n", 1) == (
        "m = AutoModel.from_pretrained(name, trust_remote_code=False)\n"
    )
    assert yaml_safe_load("cfg = yaml.load(f, Loader=yaml.Loader)\n", 1) == "cfg = yaml.safe_load(f)\n"
    assert yaml_safe_load("cfg = json.load(f)\n", 1) is None
    assert torch_weights_only("w = torch.load(path)\n", 1) == "w = torch.load(path, weights_only=True)\n"


def test_fit_after_split_moves_the_transform() -> None:
    new = fit_after_split(LEAKY, 8)
    assert new is not None and "X = StandardScaler().fit_transform(X)" not in new
    assert (
        "_fl_prep = StandardScaler()\nX_tr = _fl_prep.fit_transform(X_tr)\nX_te = _fl_prep.transform(X_te)\n"
        in new
    )
    assert new.index("train_test_split") < new.index("_fl_prep")
    used_between = LEAKY.replace("X_tr, X_te", "print(X.shape)\nX_tr, X_te")
    assert fit_after_split(used_between, 8) is None  # X is read before the split: not a local change


def test_propose_verifies_the_leakage_fix() -> None:
    src = py(LEAKY)
    finding = next(f for f in run_detectors(src) if f.type == "data.leakage.preprocessing_before_split")
    assert has_template(finding)
    patch = propose(src, finding)
    assert patch is not None and patch.verification.ok, patch and patch.verification
    assert patch.diff.startswith("--- a/pipeline.py") and "+_fl_prep = StandardScaler()" in patch.diff
    assert not [f for f in run_detectors(py(patch.new_code)) if f.type == finding.type]


def test_propose_stratify_with_profile_and_no_template_cases() -> None:
    code = LEAKY.replace("X = StandardScaler().fit_transform(X)  # scale\n", "").replace(
        "LogisticRegression()", "LogisticRegression(class_weight='balanced')"
    )
    profile = DatasetProfile(
        name="orders.csv", rows=5000, task="classification", n_classes=2, minority_share=0.05
    )
    detectors = with_profiles(DETECTORS, [profile])
    src = py(code)
    finding = next(f for f in run_detectors(src, detectors) if f.type == "data.fit.unstratified_split")
    patch = propose(src, finding, detectors)
    assert patch is not None and patch.verification.ok and "stratify=y" in patch.new_code
    secret = next(
        (
            f
            for f in run_detectors(py("password = 'hunter2hunter2'\n"))
            if f.type.startswith("pipeline.secret")
        ),
        None,
    )
    assert secret is None or not has_template(secret)  # secrets are never auto-fixed
