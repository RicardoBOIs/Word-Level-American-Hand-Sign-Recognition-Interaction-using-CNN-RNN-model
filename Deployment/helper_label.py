# helper_label.py
import os, json, re

def load_labels_auto(path_or_obj, split_filter=("train","val","test")):
    """
    Returns (id2label, label2id).
    - path_or_obj can be:
      * path to TXT: one label per line, or "id<space>label"
      * path to JSON
      * already-loaded Python object (dict/list)
    - split_filter applies to list-style JSON with `instances[].split`.
    """
    # already-loaded?
    if isinstance(path_or_obj, (dict, list)):
        return _labels_from_json(path_or_obj, split_filter)

    if not isinstance(path_or_obj, str) or not path_or_obj.strip():
        return {}, {}

    path = path_or_obj
    if not os.path.isfile(path):
        return {}, {}

    ext = os.path.splitext(path)[1].lower()

    if ext == ".txt":
        return _labels_from_txt(path)

    if ext == ".json":
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return _labels_from_json(data, split_filter)

    # unknown
    return {}, {}


def _labels_from_txt(path):
    labels = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s: 
                continue
            # supports "id label" OR just "label"
            m = re.match(r"^\s*(\d+)\s+(.+?)\s*$", s)
            if m:
                # keep into a dict indexed by id, then sort by id
                idx, name = int(m.group(1)), m.group(2)
                labels.append((idx, name))
            else:
                labels.append(s)

    # if (idx, name) pairs appear, sort by idx; else keep order
    if labels and isinstance(labels[0], tuple):
        labels = [name for _, name in sorted(labels, key=lambda x: x[0])]

    id2label = {i: str(name) for i, name in enumerate(labels)}
    label2id = {v: k for k, v in id2label.items()}
    return id2label, label2id


def _labels_from_json(data, split_filter):
    """
    Supports:
    1) dict-style (old WLASL): { <vid>: {"action": [gloss], "subset": ...}, ... }
    2) list-style  (your files): [ {"gloss": "church", "instances":[{"split":"train" ...}, ...]}, ... ]
    """
    # (1) dict-style (old training JSONs)
    if isinstance(data, dict):
        # {"xyz": {"action": ["WORD"], "subset": "..."}}
        if all(isinstance(v, dict) and "action" in v for v in data.values()):
            labels = sorted({v["action"][0] for v in data.values()})
            id2label = {i: str(x) for i, x in enumerate(labels)}
            return id2label, {v: k for k, v in id2label.items()}

    # (2) list-style with "gloss" and "instances"
    if isinstance(data, list) and data and isinstance(data[0], dict) and "gloss" in data[0]:
        if split_filter:
            keep = set()
            for entry in data:
                gloss = entry.get("gloss")
                insts = entry.get("instances") or []
                if any((inst.get("split") in split_filter) for inst in insts):
                    keep.add(gloss)
            labels = sorted(keep)
        else:
            labels = sorted({entry.get("gloss") for entry in data})

        id2label = {i: str(x) for i, x in enumerate(labels)}
        return id2label, {v: k for k, v in id2label.items()}

    # unknown JSON structure
    return {}, {}
