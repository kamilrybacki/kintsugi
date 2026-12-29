"""Turns models into C, in two ways for trees, so that the compiler can do its best for everybody.

Each file has one function: `int ask(const float *x)` returns the class. Scaling is folded into the weights.
"""

import json
import tempfile

import numpy as np

HEAD = "#include <stdint.h>\n"


def number(value):
    text = f"{np.float32(value):.9g}"
    return (text if any(mark in text for mark in ".en") else text + ".0") + "f"


def numbers(values):
    return ",".join(number(value) for value in np.ravel(values))


def below(threshold):
    """The largest `float` that isn't above it, so that comparing with it gives the same."""
    single = np.float32(threshold)
    return np.nextafter(single, np.float32(-np.inf)) if single > threshold else single


# Networks and linear models


def dense(layers, classes):
    """`layers` are pairs of weights (inputs by neurons) and biases, with a ReLU between them. All neurons take the
    next input together, because compilers can turn that into vector instructions."""
    code, width = [HEAD], layers[0][0].shape[0]
    for k, (weights, biases) in enumerate(layers):
        code.append(f"static const float w{k}[{weights.shape[0]}][{weights.shape[1]}]={{{numbers(weights)}}};")
        code.append(f"static const float b{k}[{len(biases)}]={{{numbers(biases)}}};")
    code.append("int ask(const float *restrict x){")
    before = "x"
    for k, (weights, biases) in enumerate(layers):
        inputs, neurons = weights.shape
        code.append(f"float v{k}[{neurons}];for(int n=0;n<{neurons};n++)v{k}[n]=b{k}[n];")
        code.append(f"for(int i=0;i<{inputs};i++)for(int n=0;n<{neurons};n++)v{k}[n]+={before}[i]*w{k}[i][n];")
        if k + 1 < len(layers):
            code.append(f"for(int n=0;n<{neurons};n++)v{k}[n]=v{k}[n]>0?v{k}[n]:0;")
        before = f"v{k}"
    code.append(choose(before, classes) + "}")
    return {"arrays": "\n".join(code)}


def choose(name, classes):
    if classes == 2:
        return f"return {name}[0]>0;"
    return f"int best=0;for(int i=1;i<{classes};i++)if({name}[i]>{name}[best])best=i;return best;"


def scaled(pipeline, layers):
    scaler = pipeline[0]
    weights, biases = layers[0]
    folded = weights / scaler.scale_[:, None]
    return [(folded, biases - scaler.mean_ @ folded), *layers[1:]]


def logistic(pipeline, classes):
    model = pipeline[-1]
    return dense(scaled(pipeline, [(model.coef_.T, model.intercept_)]), classes)


def network(pipeline, classes):
    model = pipeline[-1]
    return dense(scaled(pipeline, list(zip(model.coefs_, model.intercepts_))), classes)


# Trees. Each is a list of nodes: (input, threshold, left, right) with `x <= threshold` to the left, or (None, value).


def from_sklearn(tree, votes):
    """Leaves of a forest vote with shares, those of a single tree with their class."""
    found, nodes = tree.tree_, []
    for i in range(found.node_count):
        if found.children_left[i] < 0:
            share = found.value[i][0] / found.value[i][0].sum()
            nodes.append((None, share if votes else int(share.argmax())))
        else:
            nodes.append((found.feature[i], below(found.threshold[i]), found.children_left[i], found.children_right[i]))
    return nodes


def from_lightgbm(root):
    nodes = []

    def add(node):
        at = len(nodes)
        nodes.append(None)
        if "leaf_value" in node:
            nodes[at] = (None, node["leaf_value"])
        else:
            left, right = add(node["left_child"]), add(node["right_child"])
            nodes[at] = (node["split_feature"], below(node["threshold"]), left, right)
        return at

    add(root)
    return nodes


def from_xgboost(root):
    nodes = []

    def add(node):
        at = len(nodes)
        nodes.append(None)
        if "leaf" in node:
            nodes[at] = (None, node["leaf"])
        else:
            children = {child["nodeid"]: child for child in node["children"]}
            left, right = add(children[node["yes"]]), add(children[node["no"]])
            # XGBoost goes to the left if `x < threshold`.
            threshold = np.nextafter(np.float32(node["split_condition"]), np.float32(-np.inf))
            nodes[at] = (int(node["split"][1:]), threshold, left, right)
        return at

    add(root)
    return nodes


def as_branches(trees, classes, start, leaf):
    """Nested questions, one function per tree."""
    code = [HEAD]
    for k, nodes in enumerate(trees):

        def write(at):
            node = nodes[at]
            if node[0] is None:
                return leaf(k, node[1])
            return f"if(x[{node[0]}]<={number(node[1])}){{{write(node[2])}}}else{{{write(node[3])}}}"

        code.append(f"static void t{k}(const float *restrict x,float *restrict s){{{write(0)}}}")
    outputs = len(start)
    code.append(f"int ask(const float *restrict x){{float s[{outputs}]={{{numbers(start)}}};")
    code.append("".join(f"t{k}(x,s);" for k in range(len(trees))) + choose("s", classes) + "}")
    return "\n".join(code)


def as_arrays(trees, classes, start, output):
    """All nodes in one list. A leaf points to its value, and equal values are kept once."""
    values, known, threshold, feature, left, roots = [], {}, [], [], [], []
    wide = isinstance(trees[0][0][1] if trees[0][0][0] is None else next(n[1] for n in trees[0] if n[0] is None), np.ndarray)
    for nodes in trees:
        roots.append(len(threshold))
        # Children next to each other, so that one position is enough.
        order, at = [0], 0
        place = {0: 0}
        while at < len(order):
            node = nodes[order[at]]
            if node[0] is not None:
                for child in node[2:]:
                    place[child] = len(order)
                    order.append(child)
            at += 1
        for i in order:
            node = nodes[i]
            if node[0] is None:
                key = node[1].astype(np.float32).tobytes() if wide else np.float32(node[1]).tobytes()
                if key not in known:
                    known[key] = len(known)
                    values.append(node[1])
                threshold.append(0)
                feature.append(-1)
                left.append(known[key])
            else:
                threshold.append(node[1])
                feature.append(node[0])
                left.append(place[node[2]])
    small = lambda all: "uint16_t" if max(all) < 65_536 else "uint32_t"
    outputs, width = len(start), len(start) if wide else 1
    add = f"for(int i=0;i<{outputs};i++)s[i]+=v[at*{width}+i];" if wide else f"s[{output}]+=v[at];"
    return "\n".join([
        HEAD,
        f"static const struct{{float t;int16_t f;{small(left)} l;}} n[]={{{','.join(f'{{{number(t)},{f},{l}}}' for t, f, l in zip(threshold, feature, left))}}};",
        f"static const float v[]={{{numbers(values)}}};",
        f"static const {small(roots)} r[]={{{','.join(map(str, roots))}}};",
        f"int ask(const float *restrict x){{float s[{outputs}]={{{numbers(start)}}};",
        f"for(int k=0;k<{len(trees)};k++){{unsigned b=r[k],at=b;while(n[at].f>=0)at=b+n[at].l+(x[n[at].f]>n[at].t);at=n[at].l;{add}}}",
        choose("s", classes) + "}",
    ])


def tree(model, classes):
    nodes = from_sklearn(model, votes=False)

    def write(at):
        node = nodes[at]
        if node[0] is None:
            return f"return {node[1]};"
        return f"if(x[{node[0]}]<={number(node[1])}){{{write(node[2])}}}else{{{write(node[3])}}}"

    return {"branches": f"{HEAD}int ask(const float *restrict x){{{write(0)}}}"}


def forest(model, classes):
    trees = [from_sklearn(one, votes=True) for one in model.estimators_]
    leaf = lambda _, share: "".join(f"s[{i}]+={number(value)};" for i, value in enumerate(share) if value)
    arrays = as_arrays(trees, classes, [0.0] * classes, None)
    branches = as_branches(trees, classes, [0.0] * classes, leaf)
    if classes == 2:
        arrays, branches = (code.replace("return s[0]>0;", "return s[1]>s[0];") for code in (arrays, branches))
    return {"arrays": arrays, "branches": branches}


def boosted(trees, classes, start):
    outputs = len(start)
    leaf = lambda k, value: f"s[{k % outputs}]+={number(value)};"
    return {
        "arrays": as_arrays(trees, classes, start, f"k%{outputs}"),
        "branches": as_branches(trees, classes, start, leaf),
    }


def lightgbm(model, classes):
    trees = [from_lightgbm(one["tree_structure"]) for one in model.booster_.dump_model()["tree_info"]]
    return boosted(trees, classes, [0.0] * (1 if classes == 2 else classes))


def xgboost(model, classes):
    booster = model.get_booster()
    trees = [from_xgboost(json.loads(one)) for one in booster.get_dump(dump_format="json")]
    base = json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"]
    base = np.atleast_1d(np.array(json.loads(base), float))
    if classes == 2:
        start = np.log(base / (1 - base))
    else:
        start = np.resize(base, classes)
    return boosted(trees, classes, start)


def catboost(model, classes):
    """Its trees ask the same question on each level, so an answer is a few comparisons and a look at a list."""
    with tempfile.NamedTemporaryFile(suffix=".json") as file:
        model.save_model(file.name, format="json")
        found = json.load(open(file.name, encoding="utf-8"))
    outputs = 1 if classes == 2 else classes
    scale, bias = found["scale_and_bias"]
    borders, features, values, starts, depths = [], [], [], [], []
    for one in found["oblivious_trees"]:
        starts.append(len(values))
        depths.append(len(one["splits"] or []))
        for split in one["splits"] or []:
            assert split["split_type"] == "FloatFeature"
            features.append(split["float_feature_index"])
            borders.append(split["border"])
        values.extend(one["leaf_values"])
    bias = np.resize(np.atleast_1d(bias), outputs) / scale
    return {"arrays": "\n".join([
        HEAD,
        f"static const float b[]={{{numbers(borders)}}};",
        f"static const int16_t f[]={{{','.join(map(str, features))}}};",
        f"static const float v[]={{{numbers(values)}}};",
        f"static const uint8_t d[]={{{','.join(map(str, depths))}}};",
        f"int ask(const float *restrict x){{float s[{outputs}]={{{numbers(bias)}}};",
        "const float *q=b,*w=v;const int16_t *g=f;",
        f"for(int k=0;k<{len(depths)};k++){{unsigned at=0;int e=d[k];for(int j=0;j<e;j++)at|=(unsigned)(x[g[j]]>q[j])<<j;",
        f"for(int i=0;i<{outputs};i++)s[i]+=w[at*{outputs}+i];q+=e;g+=e;w+={outputs}<<e;}}",
        choose("s", classes) + "}",
    ])}


EXPORT = {
    "logistic regression": logistic, "decision tree": tree, "random forest": forest, "LightGBM": lightgbm,
    "XGBoost": xgboost, "CatBoost": catboost, "network, 16": network, "network, 100": network,
}
