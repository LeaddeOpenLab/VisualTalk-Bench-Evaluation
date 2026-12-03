from PIL import Image,ImageDraw
import pytest

from presentation_bench.pointing.scenes import detect, pages_from_cuts


def test_histogram_scene_detection_ignores_motion_and_finds_page_change(tmp_path):
    frames=[]
    for i in range(24):
        color=(15,30,45) if i<12 else (70,90,110)
        image=Image.new('RGB',(640,360),color)
        draw=ImageDraw.Draw(image)
        x=400+(i%6)*8
        draw.rectangle((x,140,x+50,290),fill=(180,150,130))
        path=tmp_path/f'f{i}.png';image.save(path)
        frames.append({'id':f'f{i}','path':str(path),'time':i*.2})
    result=detect(frames,tmp_path)
    assert [c['index'] for c in result['cuts']]==[12]
    assert result['cuts'][0]['boundary_interval']==pytest.approx([2.2,2.4])
    assert result['vlm_page_requests']==0


def test_cut_sample_is_unknown_and_new_scene_has_its_own_anchor():
    frames=[{'id':f'f{i}','time':i*.2} for i in range(15)]
    pages,checks=pages_from_cuts(frames,{'cuts':[{'index':5},{'index':10}]})
    assert [p['anchor']['id'] for p in pages]==['f0','f6','f11']
    assert [r['frame_id'] for r in checks]==[f['id'] for f in frames]
    assert checks[5]['page_id'] is None and checks[10]['page_id'] is None
    assert checks[4]['page_id']!=checks[6]['page_id']
    assert all(f['id'] not in ('f5','f10') for p in pages for f in p['frames'])


def test_no_cut_keeps_single_scene_including_first_and_last_sample():
    frames=[{'id':'first','time':0.},{'id':'last','time':.2}]
    pages,checks=pages_from_cuts(frames,{'cuts':[]})
    assert len(pages)==1 and pages[0]['frames']==frames
    assert all(r['page_id']=='page_000' for r in checks)


def test_dissolve_waits_for_stable_frame_before_registering_new_targets():
    frames=[{'id':f'f{i}','time':i*.2} for i in range(10)]
    scores=[{'frame_id':f['id'],'histogram_difference':.04 if 5<=i<=7 else .0001}
            for i,f in enumerate(frames)]
    pages,checks=pages_from_cuts(frames,{'cuts':[{'index':5}],'threshold':.003,'scores':scores})
    assert pages[1]['anchor']['id']=='f8'
    assert all(checks[i]['page_id'] is None for i in (5,6,7))
