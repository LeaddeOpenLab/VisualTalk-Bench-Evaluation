"""Normalize explicit Chinese ASR numerals without rewriting the saved transcript."""

import re


DIGITS = dict(zip('零〇一二两三四五六七八九', '001223456789'))
NUMERALS = '零〇一二两三四五六七八九十百千万亿'
PATTERN = re.compile(r'([负正+−-]?)(百分之)?([负正+−-]?)([0-9]+(?:\.[0-9]+)?|[' + NUMERALS + r']+(?:点[零〇一二两三四五六七八九0-9]+)?)')


def integer(text):
    if text.isdigit():
        return int(text)
    if all(c in DIGITS for c in text):
        return int(''.join(DIGITS[c] for c in text))
    for unit, factor in (('亿', 100000000), ('万', 10000)):
        if unit in text:
            left, right = text.split(unit, 1)
            return integer(left) * factor + (integer(right) if right else 0)
    total, digit = 0, None
    for c in text:
        if c in DIGITS:
            digit = int(DIGITS[c])
        else:
            total += (1 if digit is None else digit) * {'十': 10, '百': 100, '千': 1000}[c]
            digit = None
    return total + (digit or 0)


def normalize(text):
    def replace(match):
        before, percent, after, value = match.groups()
        # Do not turn the character in words such as 一致 or 统一 into data.
        if len(value) == 1 and value in DIGITS and not (before or percent or after):
            previous = text[match.start()-1:match.start()] if match.start() else ''
            following = text[match.end():match.end()+1]
            context = previous in '为是有共约第到达于等于乘除加减正负和与及长宽高' if previous else False
            unit = following in '个次元年月日季倍成项点米秒度人份只条种边组' if following else False
            boundary = (not previous or not '\u4e00' <= previous <= '\u9fff') and (not following or not '\u4e00' <= following <= '\u9fff')
            if not (context or unit or boundary):
                return match[0]
        # A terminal 万/亿 is a spoken scale/unit; retain it, as in 100亿元.
        suffix = ''
        if not percent and len(value) > 1 and value[-1] in '万亿':
            value, suffix = value[:-1], value[-1]
        try:
            if any(c in NUMERALS for c in value):
                whole, dot, fraction = value.partition('点')
                value = str(integer(whole)) + ('.' + ''.join(DIGITS.get(c, c) for c in fraction) if dot else '')
        except (KeyError, ValueError):
            return match[0]
        signs = before + after
        if len(signs) > 1:
            return match[0]
        sign = '-' if signs in ('负', '-', '−') else ''
        return sign + value + ('%' if percent else '') + suffix
    return PATTERN.sub(replace, text)
