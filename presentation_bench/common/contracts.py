"""Lossless model-output formatting; never infer a citation or a verdict."""

import copy
import json
import re


VERSION = 'output_contract_v7_input_coverage_retry'


class EvidenceError(ValueError):
    """Uncertain source evidence cannot be repaired by regenerating an answer."""


def validated_response(messages, send, validate_response, attempts=2, repair_guard=None,
                       retain_invalid_response=True):
    """One shared budget for JSON parsing and metric validation; no nested repairs."""
    request_messages = copy.deepcopy(messages)
    previous = None
    for attempt in range(attempts):
        raw = send(request_messages)
        choice = raw['choices'][0]
        finish = choice.get('finish_reason')
        if finish in ('length', '', None) and attempt + 1 < attempts:
            # A truncated response is not a usable partial observation. Reuse
            # the original evidence, but do not feed an unfinished repetition
            # loop back as an assistant answer for the model to imitate.
            print(f'Output incomplete ({finish!r}); retry {attempt+1}/{attempts-1}', flush=True)
            request_messages = copy.deepcopy(messages) + [{'role': 'user', 'content':
                ('The previous response reached the output limit and was incomplete. ' if finish == 'length' else
                 'The previous response was incomplete or lacked a valid completion marker. ')+
                'Return one complete compact JSON object using all the original evidence. '
                'Extract each distinct claim once per modality and list all its evidence IDs together; '
                'do not repeat the same fact for each frame or cycle through the frames. '
                'Keep all distinct claims, including negative/unknown findings, all required input IDs, '
                'and exact evidence values. Omit commentary and close every JSON array/object.'}]
            continue
        if choice.get('finish_reason') != 'stop':
            raise ValueError('incomplete model response: '+str(choice.get('finish_reason')))
        content = choice['message']['content']
        parsed = None
        try:
            parsed = parse_json(content)
            if previous is not None and repair_guard is not None:
                parsed = repair_guard(previous, parsed)
            return raw, parsed, validate_response(parsed)
        except EvidenceError:
            raise
        except (ValueError, KeyError, TypeError) as exc:
            if attempt + 1 == attempts:
                raise ValueError(f'judge schema invalid after {attempts} attempts: {type(exc).__name__}: {exc}') from exc
            previous = parsed
            print(f'Output validation failed; retry {attempt+1}/{attempts-1}: {exc}', flush=True)
            diagnostic = type(exc).__name__+': '+str(exc)
            if isinstance(exc, json.JSONDecodeError):
                diagnostic += ('\nInvalid JSON near character '+str(exc.pos)+': '+
                               repr(content[max(0, exc.pos-100):exc.pos+100])+
                               '\nEach object member needs a quoted key, colon, and ONE value. '
                               'Do not put keyless comma-separated values after a member. '
                               'String fields must remain a single JSON string; preserve all their values inside that string. '
                               'Check quotes, commas, brackets and braces before returning the complete JSON.')
            request_messages = copy.deepcopy(messages)
            if retain_invalid_response:
                request_messages.append({'role': 'assistant', 'content': content if isinstance(content, str) else ''})
            request_messages.append({'role': 'user', 'content':
                 'Your JSON failed validation: '+diagnostic+
                 '\nReturn the complete corrected JSON, using the same evidence and exact schema. '
                 'Preserve every valid observation and its ID, including negative/unknown findings. '
                 'Cover all required ORIGINAL INPUT evidence IDs and content. Correct invalid fields and '
                 'include missing items. Invented output claims or claims copied from context outside the '
                 'requested scope are not valid observations: remove those extraneous items, without '
                 'dropping any actual input evidence. Do not rewrite valid findings, invent evidence, or '
                 'change findings to improve a score. Return the complete result, not a patch.'})


class ContractError(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__('output contract violated: '+json.dumps(issues, ensure_ascii=False))


def parse_json(content):
    """Accept a complete JSON fence; reject ambiguous keys/non-JSON numbers."""
    if not isinstance(content, str):
        raise ContractError([{'path': '$', 'rule': 'json_text', 'received': type(content).__name__}])
    fenced = re.fullmatch(r'\s*```(?:json)?\s*\n([\s\S]*?)\n```\s*', content)
    if fenced: content = fenced[1]
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ContractError([{'path': '$', 'rule': 'duplicate_json_key', 'key': key}])
            result[key] = value
        return result
    def constant(value):
        raise ContractError([{'path': '$', 'rule': 'invalid_json_constant', 'received': value}])
    return json.loads(content, object_pairs_hook=pairs, parse_constant=constant)


def validate(value, schema):
    """Validate our output-schema subset before any metric code consumes JSON.

    Schemas are defined below, not supplied externally. This deliberately uses
    only object/array/string/null, required, enum, lengths and uniqueItems.
    """
    issues = []
    kinds = {'object': dict, 'array': list, 'string': str, 'null': type(None)}
    def visit(item, spec, path):
        types = spec.get('type')
        types = [types] if isinstance(types, str) else types
        if types and not any(type(item) is kinds[kind] for kind in types):
            issues.append({'path': path, 'rule': 'type', 'expected': types, 'received': type(item).__name__})
            return
        if 'enum' in spec and not any(type(item) is type(option) and item == option for option in spec['enum']):
            issues.append({'path': path, 'rule': 'enum', 'allowed': spec['enum'], 'received': item})
        if isinstance(item, dict):
            for key in spec.get('required', []):
                if key not in item: issues.append({'path': path+'.'+key, 'rule': 'required'})
            for key, child in spec.get('properties', {}).items():
                if key in item: visit(item[key], child, path+'.'+key)
        elif isinstance(item, list):
            if len(item) < spec.get('minItems', 0):
                issues.append({'path': path, 'rule': 'minItems', 'expected': spec['minItems']})
            if spec.get('uniqueItems'):
                literals = [json.dumps(x, sort_keys=True, ensure_ascii=False) for x in item]
                if len(set(literals)) != len(literals): issues.append({'path': path, 'rule': 'uniqueItems'})
            for index, child in enumerate(item): visit(child, spec.get('items', {}), f'{path}[{index}]')
        elif isinstance(item, str) and len(item.strip()) < spec.get('minLength', 0):
            issues.append({'path': path, 'rule': 'nonempty_string'})
    visit(value, schema, '$')
    if issues: raise ContractError(issues)
    return value


def text(choices=None, *, nonempty=False, nullable=False):
    spec = {'type': ['string', 'null'] if nullable else 'string'}
    if choices is not None: spec['enum'] = list(choices)+([None] if nullable else [])
    if nonempty: spec['minLength'] = 1
    return spec


def array(items, *, nonempty=False, unique=False):
    return {'type': 'array', 'items': items, 'minItems': int(nonempty), 'uniqueItems': unique}


def object_fields(properties, required=None):
    return {'type': 'object', 'properties': properties,
            'required': list(properties) if required is None else list(required)}


def facts_schema(quote_ids, evidence_ids, *, strict=True):
    fields = {'id': text(nonempty=True), 'text': text(nonempty=True),
              'modality': text(['speech', 'visual']),
              'verdict': text(['supported', 'unsupported', 'unknown', 'not_supported']),
              'quote_id': text(quote_ids, nullable=True),
              'evidence': array(text(evidence_ids), nonempty=True)}
    row = object_fields(fields, None if strict else ['id', 'text', 'verdict', 'evidence'])
    return object_fields({'facts': array(row)})


def speech_schema(segment_ids):
    fields = {'id': text(nonempty=True), 'text': text(nonempty=True), 'quote': text(nonempty=True),
              'segment_ids': array(text(segment_ids), nonempty=True, unique=True),
              'kind': text(['fact', 'numeric', 'comparison', 'visual_reference', 'transition']),
              'reason': text(nonempty=True)}
    return object_fields({'claims': array(object_fields(fields)), 'errors': array(text())}, required=['claims'])


def pointing_schema(utterance_ids, *, literal_values=None):
    fields = {'kind': text(['target', 'exclude', 'unknown']),
              'utterance_ids': array(text(utterance_ids), nonempty=True, unique=True),
              'identity': object_fields({key: text() for key in ('metric', 'series', 'value', 'unit')}),
              'measurement': text(['growth', 'amount', 'other']), 'reason': text(nonempty=True)}
    if literal_values is not None:
        fields['identity']['properties']['value'] = text(list(dict.fromkeys(['', *literal_values])))
    return object_fields({'segments': array(object_fields(fields))})


def reference(value, allowed):
    """Resolve whitespace/zero padding only, and only to one supplied ID."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if stripped in allowed:
        return stripped
    match = re.fullmatch(r'(.*?)([0-9]+)', stripped)
    if not match:
        return value
    matches = []
    for ident in allowed:
        candidate = re.fullmatch(r'(.*?)([0-9]+)', ident)
        if candidate and candidate[1] == match[1] and int(candidate[2]) == int(match[2]):
            matches.append(ident)
    return matches[0] if len(matches) == 1 else value


def references(value, allowed):
    if isinstance(value, str):
        value = [value]
    if isinstance(value, list):
        return [reference(item, allowed) for item in value]
    return value


def rows(value, key, prefix=None):
    """Copy JSON rows; new observation IDs are labels, not evidence references."""
    if not isinstance(value, dict) or not isinstance(value.get(key), list):
        raise ValueError(f'{key} must be a JSON array')
    result = copy.deepcopy(value)
    if any(not isinstance(row, dict) for row in result[key]):
        raise ValueError(f'every {key} item must be a JSON object')
    if prefix:
        occupied = {row['id'] for row in result[key] if isinstance(row.get('id'), str) and row['id']}
        seen = set()
        for index, row in enumerate(result[key]):
            ident = row.get('id')
            if not isinstance(ident, str) or not ident or ident in seen:
                ident = f'{prefix}_{index:04d}'
                while ident in occupied:
                    ident = prefix+'_'+ident
                row['id'] = ident
                occupied.add(ident)
            seen.add(ident)
    return result


def contract(**catalogues):
    return ('\n【统一输出协议】\n按本指标要求完整覆盖输入，不遗漏难判断的内容。'
            '\n只输出一个完整JSON对象，不加Markdown代码块、解释文字或重复键。'
            '\n字段名称和类型严格遵守output_schema（如提供）。数组始终使用[]，不要用字符串或对象代替。'
            '\n枚举字段只能选一个列出的合法值，不能输出“a/b”、字段说明或示例占位符。'
            '\n引用编号必须逐字复制本次合法清单，不得按位置猜编号、改前缀或自行编造。'
            '\n引文、数值、单位和正负号必须与实际证据对应，证据不足时遵守本指标既有规则。'
            '\n返回前内部检查：必填字段、类型、合法编号、重复/漏项、引用范围和原话对应关系。'
            '检查过程不要输出；不能删掉失败项、改证据或改结论来通过检查。\n'
            + json.dumps(catalogues, ensure_ascii=False))


def preserve_rows(previous, repaired, protected, key='id'):
    """A format retry cannot discard or rewrite already validated rows."""
    def identity(row):
        value = row[key]
        return tuple(value) if isinstance(value, list) else value
    old = {identity(row): row for row in previous if identity(row) in protected}
    found = [identity(row) for row in repaired]
    missing = set(old)-set(found)
    if missing:
        raise ValueError('format repair omitted protected rows: '+str(sorted(missing)))
    return [copy.deepcopy(old.get(identity(row), row)) for row in repaired]
