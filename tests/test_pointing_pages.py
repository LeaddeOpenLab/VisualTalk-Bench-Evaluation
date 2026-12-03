import copy
import json

import pytest
from PIL import Image, ImageDraw

from presentation_bench.pointing import identity as bar
from presentation_bench.pointing import identity as pages


def frame(tmp_path, name, time, shift=0):
    path=tmp_path/(name+'.png')
    image=Image.new('RGB',(600,400),(20,30,40)); draw=ImageDraw.Draw(image)
    draw.rectangle((100+shift,100,399+shift,123),fill=(80,200,140))
    draw.rectangle((100+shift,150,419+shift,173),fill=(80,160,220))
    image.save(path)
    return {'id':name,'time':time,'path':path.name,'original_frame_index':round(time*25)}


def target(year='2025年末', value='59257.77'):
    return {'status':'resolved','identity':{'metric':'资产总额','series':year,'value':value,'unit':'亿元'},
            'evidence':[],'reason':'actual audio target'}


class Client:
    def __init__(self, page_ids, empty=(), unknown=()):
        self.page_ids=page_ids; self.empty=set(empty); self.unknown=set(unknown); self.catalog_frames=[]

    def request(self,name,prompt,content):
        metadata=json.loads(content[0]['text'])
        if 'reference_frame_id' in metadata:
            reference=metadata['reference_frame_id']
            return {'frames':[{'frame_id':fid,'state':
                'unknown' if fid in self.unknown else 'same' if self.page_ids[fid]==self.page_ids[reference] else 'changed',
                'evidence':'visible page content and layout comparison'} for fid in metadata['expected_frame_ids']]}
        fid=metadata['frame_id']; self.catalog_frames.append(fid)
        assert '59257.77' not in content[0]['text'] and 'target_category' not in content[0]['text']
        assert 'hand_id' not in content[0]['text'] and 'direction_start' not in content[0]['text']
        return {'bars':[] if fid in self.empty else [
            {'candidate_id':identifier,'metric_quote':'资产总额','series_quote':year,
             'value_quote':'59,2' if i else '', 'unit_quote':'',
             'evidence':'category and legend uniquely identify this complete bar; number partly hidden'}
            for i,(identifier,year) in enumerate(zip(metadata['candidate_ids'],('2024年末','2025年末')))]}




















@pytest.mark.parametrize('name',['资产总额','吸收存款本金余额','发放贷款和垫款本金总额'])
def test_structured_growth_target_matches_visible_growth_name(name):
    visual={'metric_quote':name+'增速','series_quote':'','bar_bbox_pixels':[10,20,30,40]}
    assert pages.select_target([visual],{'metric':name,'series':''},'growth') is visual
    assert pages.select_target([visual],{'metric':name,'series':''},'amount') is None


def test_level_and_growth_on_same_page_remain_distinct():
    amount={'metric_quote':'资产总额','series_quote':'2025年末'}
    growth={'metric_quote':'资产总额增长率','series_quote':'2025年末'}
    identity={'metric':'资产总额','series':'2025年末'}
    assert pages.select_target([amount,growth],identity,'growth') is growth
    assert pages.select_target([amount,growth],identity,'amount') is amount
    assert pages.select_target([growth],{**identity,'series':'2024年末'},'growth') is None


def test_bare_year_matches_year_label_without_collapsing_period_qualifiers():
    visual={'metric_quote':'营业收入','series_quote':'2024年'}
    identity={'metric':'营业收入','series':'2024'}
    assert pages.select_target([visual],identity,'amount') is visual
    for series in ('2025','2024年末','2024年初','2024年第二季度'):
        assert pages.select_target([visual],{**identity,'series':series},'amount') is None
    duplicate={**visual,'series_quote':'2024'}
    assert pages.select_target([visual,duplicate],identity,'amount') is None


@pytest.mark.parametrize('year', [1999, 2024, 2026, 2031])
@pytest.mark.parametrize('half', ['上半年', '下半年'])
@pytest.mark.parametrize('metric', ['营业收入', '研发费用', '学生人数'])
def test_half_year_typography_matches_without_collapsing_other_periods(year, half, metric):
    from presentation_bench.pointing.binding import compatible
    visual = {'metric_quote':metric, 'series_quote':f'{year}{half}'}
    identity = {'metric':metric, 'series':f'{year}年{half}'}
    assert pages.select_target([visual], identity, 'amount') is visual
    assert compatible(identity, 'amount', visual)
    reverse_visual = {**visual, 'series_quote':identity['series']}
    assert pages.select_target([reverse_visual], {**identity, 'series':visual['series_quote']}, 'amount') is reverse_visual
    other_half = '下半年' if half == '上半年' else '上半年'
    for period in (f'{year}年{other_half}', f'{year-1}年{half}', f'{year}年', f'{year}年Q2'):
        assert pages.select_target([visual], {**identity, 'series':period}, 'amount') is None
        assert not compatible({**identity, 'series':period}, 'amount', visual)


@pytest.mark.parametrize('series',['2025年','2025年第二季度','2025年Q2'])
def test_explicit_quarter_in_metric_and_series_has_same_identity(series):
    visual={'metric_quote':'第二季度营业收入','series_quote':series}
    identity={'metric':'营业收入','series':'2025年第二季度'}
    assert pages.select_target([visual],identity,'amount') is visual
    for period in ('2024年第二季度','2025年第一季度','第二季度','2025年'):
        assert pages.select_target([visual],{**identity,'series':period},'amount') is None
    conflict={**visual,'series_quote':'2025年第一季度'}
    assert pages.select_target([conflict],identity,'amount') is None


def test_quarter_alias_does_not_infer_an_unwritten_year():
    visual={'metric_quote':'第二季度营业收入','series_quote':''}
    assert pages.select_target([visual],{'metric':'营业收入','series':'Q2'},'amount') is visual
    assert pages.select_target([visual],{'metric':'营业收入','series':'2025年Q2'},'amount') is None


def test_similar_names_and_conflicting_growth_basis_are_not_guessed():
    visual={'metric_quote':'发放贷款和垫款本金总额增速','series_quote':''}
    assert pages.select_target([visual],{'metric':'吸收存款本金余额','series':''},'growth') is None
    yoy={'metric_quote':'资产总额同比增速','series_quote':''}
    mom={'metric_quote':'资产总额环比增速','series_quote':''}
    assert pages.select_target([mom],{'metric':'资产总额同比增长率','series':''},'growth') is None
    assert pages.select_target([yoy,mom],{'metric':'资产总额','series':''},'growth') is None


