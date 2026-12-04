"""Closed task schema and validation for language-model output."""

import json
import re
from copy import deepcopy

from jsonschema import Draft202012Validator


CATEGORIES = {
    "forklift": ("forklift", "fork lift", "fork truck", "지게차"),
    "barrel": ("barrel", "drum", "드럼통", "드럼", "배럴"),
    "cardboard box": ("cardboard box", "cardboard boxes", "carton", "box", "boxes", "골판지 상자", "종이 상자", "박스", "상자"),
    "plastic storage bin": ("plastic storage bin", "storage bin", "plastic bin", "container", "bin", "플라스틱 수납함", "수납함", "보관함"),
    "fire extinguisher": ("fire extinguisher", "extinguisher", "소화기"),
    "hand truck": ("hand truck", "dolly", "cart", "핸드 트럭", "손수레", "카트", "운반대"),
    "storage rack": ("storage rack", "shelf", "shelving", "rack", "선반", "보관대", "진열대"),
    "wooden pallet": ("wooden pallet", "wood pallet", "pallet", "나무 팔레트", "목재 팔레트", "팔레트", "파레트"),
    "entrance": ("entrance", "doorway", "entrance door", "entry", "출입구", "입구", "출입문"),
    "wall": ("wall", "벽"),
    "floor": ("floor", "ground", "바닥"),
    "door": ("door", "문"),
    "column": ("column", "post", "pillar", "기둥"),
    "wooden plank": ("wooden plank", "wood plank", "board", "나무 판자", "목재 판자", "판자", "나무판"),
}
COLORS = {
    "red": ("red", "빨간색", "빨간", "빨강", "붉은", "적색"),
    "orange": ("orange", "주황색", "주황", "오렌지색", "오렌지"),
    "yellow": ("yellow", "노란색", "노란", "노랑", "노르스름한", "황색"),
    "green": ("green", "초록색", "초록", "녹색", "초록빛"),
    "cyan": ("cyan", "teal", "turquoise", "청록색", "청록", "민트색", "청록빛"),
    "blue": ("blue", "파란색", "파란", "파랑", "푸른", "청색"),
    "purple": ("purple", "violet", "보라색", "보라"),
    "pink": ("pink", "분홍색", "분홍", "핑크색", "핑크"),
    "gray": ("gray", "grey", "회색", "회빛", "잔회색"),
    "black": ("black", "검은색", "검은", "까만", "검정", "흑색"),
    "white": ("white", "흰색", "흰", "하얀", "백색"),
    "brown": ("brown", "tan", "갈색", "황갈색", "베이지색", "베이지"),
}
RELATIONS = {
    "near": ("near", "around", "close to", "근처", "가까이", "주변", "부근"),
    "next_to": ("next to", "beside", "adjacent to", "옆", "바로 옆"),
    "left_of": ("left of", "to the left of", "left", "왼쪽", "좌측"),
    "right_of": ("right of", "to the right of", "right", "오른쪽", "우측"),
    "in_front_of": ("in front of", "front of", "front", "앞", "앞쪽"),
    "behind": ("behind", "back of", "뒤", "뒤쪽"),
    "on": ("on", "on top of", "위", "위에"),
    "under": ("under", "below", "아래", "밑"),
}
DIRECTIONAL = {"left_of", "right_of", "in_front_of", "behind"}
INTENTS = ("inspect", "find", "verify")
UNSUPPORTED = {
    "between": ("between", "사이"),
    "ordinal": ("first", "second", "third", "첫 번째", "두 번째", "세 번째", "첫번째", "두번째", "세번째"),
    "superlative": ("nearest", "closest", "furthest", "farthest", "가장 가까운", "가장 먼", "제일 가까운"),
    "direct_motion": ("cmd_vel", "좌표로 이동", "좌표로 가", "set velocity", "drive to", "go to coordinates"),
    "negation": ("아닌", "빼고", "except", "excluding"),
    "unsupported_intent": (),
    "other": (),
}
FRAME_TERMS = {
    "map": ("map frame", "map coordinates", "on the map", "map view", "지도 기준", "지도의 기준", "맵 기준"),
    "robot": ("robot frame", "robot's view", "robot perspective", "로봇 기준", "로봇 시점", "로봇이 보는"),
}
ACTION_TERMS = {
    "verify": ("검증", "맞는지", "verify", "confirm"),
    "find": ("찾아", "찾으", "find", "locate"),
    "inspect": ("점검", "확인", "inspect", "check"),
}


def object_schema(properties, required=None):
    return {
        "type": "object", "additionalProperties": False,
        "properties": properties, "required": list(properties if required is None else required),
    }


TEXT = {"type": "string", "minLength": 1, "maxLength": 80}
NULLABLE_TEXT = {**TEXT, "type": ["string", "null"]}
ATTRIBUTES = object_schema({"color": NULLABLE_TEXT}, ())
DRAFT_SCHEMA = object_schema({
    "intent": {"enum": [*INTENTS, None]},
    "target": {**object_schema({"category": NULLABLE_TEXT, "attributes": ATTRIBUTES}), "type": ["object", "null"]},
    "relations": {
        "type": "array", "maxItems": 4, "items": object_schema({
            "type": TEXT, "reference_category": TEXT, "reference_color": NULLABLE_TEXT,
            "frame": {"enum": ["map", "robot", None]},
        }, ("type", "reference_category")),
    },
    "unsupported_relations": {"type": "array", "maxItems": 4, "items": TEXT, "uniqueItems": True},
})
TASK_SCHEMA = deepcopy(DRAFT_SCHEMA)
TASK_SCHEMA["$schema"] = "https://json-schema.org/draft/2020-12/schema"
TASK_SCHEMA["properties"]["target"]["type"] = "object"
TASK_SCHEMA["properties"]["target"]["properties"]["attributes"]["properties"]["color"] = {"enum": list(COLORS)}
relation_schema = TASK_SCHEMA["properties"]["relations"]["items"]
relation_schema["properties"]["type"] = {"enum": list(RELATIONS)}
relation_schema["properties"]["reference_color"] = {"enum": list(COLORS)}
relation_schema["properties"]["frame"] = {"enum": list(FRAME_TERMS)}
TASK_SCHEMA["properties"]["unsupported_relations"]["items"] = {"enum": list(UNSUPPORTED)}
TASK_SCHEMA["properties"].update(
    schema_version={"const": "1.0"},
    task_id={"type": "string", "pattern": "^[A-Za-z0-9_-]{1,64}$"},
    required_evidence={"type": "array", "items": {"type": "string"}, "uniqueItems": True},
    max_reobservations={"type": "integer", "minimum": 0, "maximum": 1},
)
TASK_SCHEMA["required"] = list(TASK_SCHEMA["properties"])


def label_key(value):
    return " ".join(value.lower().replace("_", " ").replace("-", " ").split())


def canonical(value, aliases):
    key = label_key(value)
    return next((name for name, words in aliases.items() if key in {label_key(x) for x in (name, *words)}), key)


def mentions(text, terms):
    for term in terms:
        term = label_key(term)
        if term.isascii():
            if re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?:s|es)?(?![a-z0-9])", text):
                return True
        elif term in text:
            return True
    return False


def grounded(value, instruction, aliases):
    return mentions(instruction, (value, *aliases.get(value, ())))


def phrase_spans(text, vocabulary):
    hits = []
    for canonical_name, terms in vocabulary.items():
        for term in {label_key(word) for word in terms}:
            pattern = re.escape(term)
            if term.isascii():
                pattern = r"(?<![a-z0-9])" + pattern + r"(?:s|es)?(?![a-z0-9])"
            for match in re.finditer(pattern, text):
                hits.append((match.start(), match.end(), canonical_name))
    kept = []
    for start, end, name in sorted(hits, key=lambda item: (item[0], -(item[1] - item[0]), item[2])):
        if not kept or start >= kept[-1][1]:
            kept.append((start, end, name))
    return kept


def lexical_hints(instruction):
    text = label_key(instruction)
    color_spans = phrase_spans(text, COLORS)
    objects = []
    for start, end, name in phrase_spans(text, CATEGORIES):
        row = {"text": text[start:end], "category": name}
        for left, right, color in reversed(color_spans):
            if right <= start and not text[right:start].strip():
                row["color"] = color
                break
        objects.append(row)
    intent = next((name for name, terms in ACTION_TERMS.items() if mentions(text, terms)), None)
    unsupported = sorted(name for name, terms in UNSUPPORTED.items() if mentions(text, terms))
    if "direct_motion" in unsupported:
        intent = None
    return {"object_mentions": objects, "explicit_intent": intent, "explicit_unsupported": unsupported}


def validate(schema, value):
    error = next(Draft202012Validator(schema).iter_errors(value), None)
    if error:
        location = ".".join(map(str, error.absolute_path)) or "root"
        raise ValueError(f"{location}: {error.message}")


def parse_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON property: {key}")
            result[key] = value
        return result

    clean = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", clean, re.IGNORECASE)
    if fenced:
        clean = fenced.group(1)
    return json.loads(clean, object_pairs_hook=unique)


def normalize_draft_layout(draft):
    if not isinstance(draft, dict):
        return
    target = draft.get("target")
    if isinstance(target, dict):
        if "relations" in target and "relations" not in draft:
            draft["relations"] = target.pop("relations")
        attributes = target.setdefault("attributes", {})
        if isinstance(attributes, dict) and "color" in target:
            if "color" not in attributes or attributes["color"] == target["color"]:
                attributes["color"] = target.pop("color")
    if isinstance(draft.get("relations"), list):
        for relation in draft["relations"]:
            if isinstance(relation, dict) and isinstance(relation.get("attributes"), dict):
                attributes = relation["attributes"]
                if set(attributes) == {"color"} and (
                    "reference_color" not in relation or relation["reference_color"] == attributes["color"]
                ):
                    relation["reference_color"] = relation.pop("attributes")["color"]


def normalize(raw, task_id, instruction):
    draft = parse_json(raw)
    normalize_draft_layout(draft)
    validate(DRAFT_SCHEMA, draft)
    original = label_key(instruction)
    hints = lexical_hints(instruction)
    named = {item["category"] for item in hints["object_mentions"]}

    def category(value):
        if value is None:
            return None
        name = canonical(value, CATEGORIES)
        if not name or not grounded(name, original, CATEGORIES):
            raise ValueError(f"Category is absent from the command: {name!r}")
        return name

    def color(value, category_name):
        observations = {item.get("color") for item in hints["object_mentions"] if item["category"] == category_name}
        explicit = next(iter(observations)) if len(observations) == 1 else None
        if value is None:
            return explicit
        name = canonical(value, COLORS)
        if name not in COLORS or not grounded(name, original, COLORS):
            raise ValueError(f"Color is unsupported or absent from the command: {name!r}")
        if explicit and explicit != name:
            raise ValueError(f"Color {name!r} conflicts with the user's {explicit!r} for {category_name!r}")
        return name

    source_unsupported = set(hints["explicit_unsupported"])
    target = draft["target"] or {"category": None, "attributes": {}}
    target_name = category(target["category"])
    if not target_name and len(named) == 1 and source_unsupported.intersection({"ordinal", "superlative"}):
        target_name = next(iter(named))
    target_color = color(target["attributes"].get("color"), target_name)
    excluded = source_unsupported or {
        name if name in UNSUPPORTED else "other"
        for item in draft["unsupported_relations"] for name in [canonical(item, UNSUPPORTED)]
    }
    relations = []
    for item in draft["relations"]:
        name = canonical(item["type"], RELATIONS)
        if name not in RELATIONS:
            excluded.add(canonical(name, UNSUPPORTED) if canonical(name, UNSUPPORTED) in UNSUPPORTED else "other")
            continue
        frame = item.get("frame")
        if frame is not None and (name not in DIRECTIONAL or not grounded(frame, original, FRAME_TERMS)):
            raise ValueError(f"Unstated or inapplicable direction frame: {frame!r}")
        frames = [frame_name for frame_name in FRAME_TERMS if grounded(frame_name, original, FRAME_TERMS)]
        if frame is None and name in DIRECTIONAL and len(frames) == 1:
            frame = frames[0]
        reference_name = category(item["reference_category"])
        reference_color = color(item.get("reference_color"), reference_name)
        relation = {"type": name, "reference_category": reference_name}
        if reference_color:
            relation["reference_color"] = reference_color
        if frame:
            relation["frame"] = frame
        if relation not in relations:
            relations.append(relation)
    intent = hints["explicit_intent"] or draft["intent"]
    if "direct_motion" in source_unsupported:
        intent = None
    if intent is None:
        excluded.add("unsupported_intent")
    evidence = ["target category"] if target_name else []
    if target_color:
        evidence.append(f"{target_color} appearance")
    for row in relations:
        reference = " ".join(filter(None, (row.get("reference_color"), row["reference_category"])))
        evidence.append(f"{row['type']} {reference}".replace("_", " "))
    result = {
        "schema_version": "1.0", "task_id": task_id, "intent": intent,
        "target": {"category": target_name, "attributes": {"color": target_color} if target_color else {}},
        "relations": relations, "unsupported_relations": sorted(excluded),
        "required_evidence": list(dict.fromkeys(evidence)),
        "max_reobservations": 1 if intent in ("inspect", "verify") and target_name and not excluded else 0,
    }
    validate(TASK_SCHEMA, result)
    return result
