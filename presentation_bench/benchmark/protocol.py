"""Freeze existing scoring rules; five dimensions, seven unblended outputs."""
DIMENSIONS = {
    'Content Factuality':['visual_fact_accuracy','speech_fact_accuracy'],
    'Speech–Visual Consistency':['speech_visual_alignment'],
    'Avatar–Content Pointing':['pointing_accuracy_b','pointing_rate'],
    'Visual Quality':['avatar_visual_quality'],
    'Motion Smoothness':['jerk'],
}
DOMAINS = {'finance':(20,3),'education_zh':(40,1),'education_en':(40,1)}


def current():
    from presentation_bench.content.facts import VERSION as facts, FORMULA
    from presentation_bench.content.evaluate import STANDARD_ANSWER_VERSION
    from presentation_bench.pointing import VERSION as pointing
    from presentation_bench.pointing.scoring import WEIGHTS
    from presentation_bench.visual.evaluate import VERSION as visual
    from presentation_bench.common.qwen_asr import VERSION as asr
    return {'version':'visualtalkbench_protocol_v1', 'dimensions':DIMENSIONS,
        'stages':['shared_content','pointing','avatar_quality','jerk'],
        'versions':{'facts':facts,'content':STANDARD_ANSWER_VERSION,'pointing':pointing,
                    'visual':visual,'jerk':'coverage_aware_jerk_v2','asr':asr},
        'fact_formula':FORMULA,'pointing_weights':WEIGHTS,
        'speech_visual_formula':'100 * sum(valid grades) / (2 * valid applicable utterances)',
        'jerk':{'unit':'image_width/s^3','direction':'lower','fps':15.,'min_visibility':.5,
                'mediapipe_version':'0.10.35','missing_windows':'full value null; observed_value separate'},
        'sampling':{'content_fps':2,'pointing_hz':5.,'visual_fps':2,'visual_window_seconds':5},
        'aggregation':'repeat -> scene -> question -> source, equal weights at each level',
        'unknown_policy':'exclude unknown from valid judgments; preserve coverage; never zero-fill',
        'pointing_scope':'known_segments', 'pointing_rate_role':'supplementary',
        'content_factuality':'speech and visual reported separately; no blended score',
        'asr_language_default':'auto'}
