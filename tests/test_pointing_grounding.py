import copy
import json

import pytest
from PIL import Image

from presentation_bench.pointing import grounding as g


def proposal(**kw):
    return {'metric_quote':'勾股定理','series_quote':'','value_quote':'','unit_quote':'',
            'object_kind':'formula','content_role':'body','role_reason':'独立公式正文','bbox':[100,200,400,300],'evidence':'可见完整公式',**kw}


@pytest.mark.parametrize('box', [[-1,0,100,100],[0,0,1001,100],[100,0,0,100],
                                [0,0,float('nan'),100],[False,0,100,100],[0,0,.01,.01]])
def test_invalid_and_empty_coordinates_rejected(box):
    with pytest.raises(ValueError):g.validate_objects({'objects':[proposal(bbox=box)]},(600,400))


def test_direct_formula_box_does_not_require_pixel_candidates():
    rows=g.validate_objects({'objects':[proposal()]},(600,400))
    assert g.validate_objects([proposal()],(600,400))==rows
    assert rows[0]['bar_bbox_pixels']==[60,80,240,120]
    assert rows[0]['box_source']=='vlm_direct_verified'


def test_single_object_catalog_wrapper_preserves_all_proposals():
    objects = [proposal(), proposal(metric_quote='正文结论', object_kind='text')]
    assert g.validate_objects([{'objects': objects}], (600,400)) == g.validate_objects({'objects': objects}, (600,400))
    with pytest.raises(ValueError):
        g.validate_objects([{'objects': objects}, {'objects': []}], (600,400))


def test_ocr_radicals_deduplicate_without_flattening_formula_subscripts():
    a=g.validate_objects([proposal(metric_quote='⽔的⽣成 H₂O')],(600,400))[0]
    b=g.validate_objects([proposal(metric_quote='水的生成 H₂O')],(600,400))[0]
    assert a['metric_quote']=='水的生成 H₂O'
    assert a['raw_metric_quote']=='⽔的⽣成 H₂O'
    assert len(g.merge_catalog([a],[b]))==1
    assert a['metric_quote']!='水的生成 H2O'


def test_references_are_early_bounded_and_chronological():
    frames=[{'id':str(i),'time':10+i/5} for i in range(100)]
    chosen=g.early_frames(frames)
    assert [f['time'] for f in chosen]==[10,11,12,13]
    assert g.early_frames(frames[:1])==frames[:1]


@pytest.mark.parametrize('bare_list',[False,True])
def test_unconfirmed_box_is_not_accepted(tmp_path,bare_list):
    path=tmp_path/'frame.png';Image.new('RGB',(600,400),'white').save(path)
    rows=g.validate_objects({'objects':[proposal(),proposal(metric_quote='其他公式',bbox=[500,200,800,300])]},(600,400))
    class Client:
        def request(self,name,prompt,content):
            rows=[{'object_id':'v000','status':'confirmed','content_role':'body','reason':'完整公式'},
                  {'object_id':'v001','status':'rejected','content_role':'body','reason':'框中是其他内容'}]
            return rows if bare_list else {'objects':rows}
    accepted,checks=g.verify_objects(Client(),{'path':str(path)},tmp_path,rows,tmp_path,'test')
    assert [r['candidate_id'] for r in accepted]==['v000']
    assert len(checks)==2
    assert (tmp_path/'v000_detail.jpg').is_file()


def test_fixed_pages_keep_occluded_target_but_do_not_backfill_or_cross_pages(tmp_path,monkeypatch):
    frames=[{'id':str(i),'time':i,'path':str(tmp_path/f'{i}.png')} for i in range(5)]
    for f in frames:Image.new('RGB',(600,400),'white').save(f['path'])
    pages=[{'id':'a','anchor':frames[0],'frames':frames[:3]},
           {'id':'b','anchor':frames[3],'frames':frames[3:]}]
    checks=[{'frame_id':f['id'],'page_id':'a' if f['time']<3 else 'b'} for f in frames]
    def choose(client,fs,base,name):return ([fs[1]],{})
    def observe(client,f,base,out,name):
        if f['id']=='4':return []
        return [{**g.validate_objects({'objects':[proposal()]},(600,400))[0],
                 'reference_frame_id':f['id'],'reference_time':f['time'],'grounding_check':{'status':'confirmed'}}]
    monkeypatch.setattr(g,'choose_references',choose);monkeypatch.setattr(g,'observe',observe)
    spoken={f['id']:{'status':'resolved','identity':{'metric':'勾股定理','series':''},'measurement':'other'} for f in frames}
    rows=g.fixed_targets(None,{'frames':frames},tmp_path,spoken,tmp_path,
                         page_assigner=lambda *a:(pages,checks))
    assert [r['status'] for r in rows]==['unknown','located','located','unknown','unknown']
    assert rows[2]['bar_bbox_pixels']==rows[1]['bar_bbox_pixels']
    assert rows[2]['box_reused'] and rows[2]['reference_time']==1


def test_repeated_reference_does_not_make_duplicate_targets():
    first=g.validate_objects({'objects':[proposal()]},(600,400))[0]
    second=copy.deepcopy(first);second['bar_bbox_pixels']=[62,80,242,120]
    distant=copy.deepcopy(first);distant['bar_bbox_pixels']=[360,80,540,120]
    assert g.merge_catalog([first],[second])==[first]
    assert len(g.merge_catalog([first],[distant]))==2


def test_reference_selection_excludes_unusable_and_does_not_receive_speech(tmp_path):
    frames=[{'id':str(i),'time':i,'path':str(tmp_path/f'{i}.png')} for i in range(4)]
    for f in frames:Image.new('RGB',(10,10),'white').save(f['path'])
    class Client:
        def request(self,name,prompt,content):
            assert json.loads(content[0]['text'])=={'frame_ids':['0','1','2','3']}
            return {'frames':[{'frame_id':str(i),'visibility':'unusable' if i==0 else 'partial','reason':'visible page'} for i in range(4)],
                    'ranked_frame_ids':['0','2','1','3']}
    refs,_=g.choose_references(Client(),frames,tmp_path,'a')
    assert [f['id'] for f in refs]==['1','2']


def test_singleton_segment_response_preserves_judgment_and_rejects_multiple():
    from presentation_bench.pointing.scoring import validate_judgment
    frames=[{'id':'f0','time':0}]
    response={'status':'miss','reason':'手指向其他对象','observed_gestures':['open_palm_indicate'],
              'evidence':[{'frame_id':'f0','observation':'手在另一对象旁'}]}
    assert validate_judgment([response],frames)==validate_judgment(response,frames)
    with pytest.raises(ValueError,match='one segment'):
        validate_judgment([response,response],frames)
